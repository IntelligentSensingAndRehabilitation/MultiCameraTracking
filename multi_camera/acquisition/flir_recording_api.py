import PySpin
import simple_pyspin
from simple_pyspin import Camera, CameraError
import numpy as np
from tqdm import tqdm
import datetime
from queue import Queue
from typing import List, Callable, Awaitable
from pydantic import BaseModel
import concurrent.futures
import threading
import asyncio
import ipaddress
import json
import time
import cv2
import os
import yaml
import pandas as pd
import hashlib
import platform


# Keys configure_cameras reads from a camera YAML. Checked up front so a bad
# file is rejected before any status change or PySpin work (issue #148).
_REQUIRED_CONFIG_KEYS = ("camera-info", "acquisition-settings", "gpio-settings")
_REQUIRED_ACQUISITION_KEYS = ("exposure_time", "frame_rate", "chunk_data")

# Seconds the metadata loop waits for the cameras to reach the stop frame
# after a stop was requested, and for the camera workers to exit afterwards,
# before it gives up on a stalled or dropped camera (issue #148).
STOP_DRAIN_TIMEOUT_S = 10.0
WORKER_JOIN_TIMEOUT_S = 10.0


def load_camera_config(config_file: str) -> dict:
    """Read and validate a camera config YAML without touching any state.

    Raises:
        FileNotFoundError: the file does not exist.
        ValueError: the file is not valid YAML or lacks keys configure_cameras needs.
    """
    if not os.path.isfile(config_file):
        raise FileNotFoundError(f"Camera config not found: {config_file}")
    try:
        with open(config_file, "r") as file:
            config = yaml.safe_load(file)
    except yaml.YAMLError as e:
        raise ValueError(f"Camera config {config_file} is not valid YAML: {e}") from e
    if not isinstance(config, dict):
        raise ValueError(f"Camera config {config_file} is not a YAML mapping")  # noqa: TRY004
    missing = [k for k in _REQUIRED_CONFIG_KEYS if k not in config]
    settings = config.get("acquisition-settings")
    if isinstance(settings, dict):
        missing += [
            f"acquisition-settings.{k}"
            for k in _REQUIRED_ACQUISITION_KEYS
            if k not in settings
        ]
    elif "acquisition-settings" in config:
        missing.append("acquisition-settings (must be a mapping)")
    if missing:
        raise ValueError(f"Camera config {config_file} is missing: {', '.join(missing)}")
    if not isinstance(config["camera-info"], dict) or not config["camera-info"]:
        raise ValueError(f"Camera config {config_file} lists no cameras in camera-info")
    return config


def camera_allowlist() -> set[str] | None:
    """Serials from ``MCT_CAMERA_ALLOWLIST`` (comma separated), or None if unset.

    When set, reset_cameras only resets these cameras, so a shared camera
    network's other rigs are never power-cycled by this server.
    """
    raw = os.environ.get("MCT_CAMERA_ALLOWLIST", "").strip()
    if not raw:
        return None
    return {s.strip() for s in raw.split(",") if s.strip()}


# Data structures we will expose outside this library
class CameraStatus(BaseModel):
    # This contains the information from init_camera
    SerialNumber: str
    Status: str = "Not Initialized"
    # PixelSize: float = 0.0
    PixelFormat: str = ""
    BinningHorizontal: int = 0
    BinningVertical: int = 0
    Width: int = 0
    Height: int = 0
    SyncOffset: float = 0.0


def select_interface(interface, cameras):
    # This method takes in an interface and list of cameras (if a config
    # file is provided) or number of cameras. It checks if the current
    # interface has cameras and returns a list of valid camera IDs or
    # number of cameras

    print("Update cameras:", interface.UpdateCameras())

    # Check the current interface to see if it has cameras
    interface_cams = interface.GetCameras()
    # Get the number of cameras on the current interface
    num_interface_cams = interface_cams.GetSize()

    retval = None

    if num_interface_cams > 0:
        # If camera list is passed, confirm all SNs are valid
        if isinstance(cameras, list):
            camera_id_list = []

            for c in cameras:
                cam = interface_cams.GetBySerial(str(c))
                if cam.IsValid():
                    camera_id_list.append(str(c))

                del cam  # must release handle

            # if the camera_ID_list does not contain any valid cameras
            # based on the serial numbers present in the config file
            # return None
            if len(camera_id_list) > 0:
                # Find any invalid IDs in the config
                invalid_ids = [c for c in cameras if str(c) not in camera_id_list]

                if invalid_ids:
                    print(
                        f"The following camera ID(s) from are missing: {invalid_ids} but continuing"
                    )

                retval = camera_id_list

        # If num_cams is passed, confirm it is less than or equal to
        # the size of interface_cams and return the correct num_cams
        if isinstance(cameras, int):
            # if num_cams is larger than the # cameras on current interface,
            # raise an error
            assert cameras <= num_interface_cams, (
                f"num_cams={cameras} but the current interface only has {num_interface_cams} cameras."
            )

            # Otherwise, set num_cams to the # of available cameras
            num_cams = cameras
            print(
                f"No config file passed. Selecting the first {num_cams} cameras in the list."
            )

            retval = num_cams

    # need to make sure we release this handle
    interface_cams.Clear()

    # If there are no cameras on the interface, return None
    return retval


def _mac_str_to_int(mac: str) -> int:
    """``aa:bb:cc:dd:ee:ff`` → integer, matches PySpin's MAC node format."""
    return int(mac.replace(":", "").replace("-", ""), 16)


def _ipv4_to_int(ip: str) -> int:
    parts = [int(p) for p in ip.split(".")]
    if len(parts) != 4:
        raise ValueError(f"Invalid IPv4 address: {ip}")
    return (parts[0] << 24) | (parts[1] << 16) | (parts[2] << 8) | parts[3]


def _enumerate_camera_ips(
    system: "PySpin.SystemPtr",
    subnet: "ipaddress.IPv4Network",
) -> tuple[set[str], list[tuple[str, int, str]]]:
    """Walk every interface + camera attached to ``system``, return
    ``(on_subnet_ips_in_use, off_subnet_camera_list)`` where the second
    is a list of ``(serial, mac_int, current_ip)`` tuples for cameras
    whose IP is NOT in ``subnet``.

    Read-only — never calls ``Camera.Init()``. Used by
    :func:`FlirRecorder.force_camera_ip` (and by the CLI rescue script)
    both up-front (to pick a free IP and find the target) and again
    after settle (to verify the camera moved). Caller is responsible
    for the lifetime of ``system``; this just borrows it.
    """
    in_use: set[str] = set()
    off: list[tuple[str, int, str]] = []
    iface_list = system.GetInterfaces()
    try:
        for iface_idx in range(iface_list.GetSize()):
            iface = iface_list.GetByIndex(iface_idx)
            cam_list = iface.GetCameras()
            try:
                for cam_idx in range(cam_list.GetSize()):
                    cam = cam_list.GetByIndex(cam_idx)
                    try:
                        tl = cam.GetTLDeviceNodeMap()
                        serial_node = PySpin.CStringPtr(
                            tl.GetNode("DeviceSerialNumber")
                        )
                        if not (
                            PySpin.IsAvailable(serial_node)
                            and PySpin.IsReadable(serial_node)
                        ):
                            continue
                        serial = serial_node.GetValue()
                        ip_node = PySpin.CIntegerPtr(
                            tl.GetNode("GevDeviceIPAddress")
                        )
                        if not (
                            PySpin.IsAvailable(ip_node)
                            and PySpin.IsReadable(ip_node)
                        ):
                            continue
                        cur_ip = str(ipaddress.IPv4Address(ip_node.GetValue()))
                        try:
                            cur_ip_addr = ipaddress.IPv4Address(cur_ip)
                        except (ValueError, ipaddress.AddressValueError):
                            continue
                        if cur_ip_addr in subnet:
                            in_use.add(cur_ip)
                            continue
                        mac_int = PySpin.CIntegerPtr(
                            tl.GetNode("GevDeviceMACAddress")
                        ).GetValue()
                        off.append((serial, mac_int, cur_ip))
                    finally:
                        del cam
            finally:
                cam_list.Clear()
    finally:
        iface_list.Clear()
    return in_use, off


def _force_one_camera_ip(
    system: "PySpin.SystemPtr",
    target_mac: int,
    new_ip_int: int,
    mask_int: int,
    gateway_int: int,
) -> bool:
    """Re-enumerate ``system``, find the camera whose MAC matches
    ``target_mac``, write ``GevDeviceForce*`` on its
    ``GetTLDeviceNodeMap()``, and execute ``GevDeviceForceIP``. All
    writes and the Execute happen inside one ``CameraPtr`` scope so
    Spinnaker targets through the handle. Returns ``True`` if the
    target was found (the packet was sent), ``False`` otherwise.

    Caller is responsible for waiting + verifying the camera actually
    moved — see :func:`_enumerate_camera_ips`.
    """
    iface_list = system.GetInterfaces()
    try:
        for iface_idx in range(iface_list.GetSize()):
            iface = iface_list.GetByIndex(iface_idx)
            cam_list = iface.GetCameras()
            try:
                for cam_idx in range(cam_list.GetSize()):
                    cam = cam_list.GetByIndex(cam_idx)
                    try:
                        tl = cam.GetTLDeviceNodeMap()
                        this_mac = PySpin.CIntegerPtr(
                            tl.GetNode("GevDeviceMACAddress")
                        ).GetValue()
                        if this_mac != target_mac:
                            continue
                        PySpin.CIntegerPtr(
                            tl.GetNode("GevDeviceForceIPAddress")
                        ).SetValue(new_ip_int)
                        PySpin.CIntegerPtr(
                            tl.GetNode("GevDeviceForceSubnetMask")
                        ).SetValue(mask_int)
                        PySpin.CIntegerPtr(
                            tl.GetNode("GevDeviceForceGateway")
                        ).SetValue(gateway_int)
                        PySpin.CCommandPtr(
                            tl.GetNode("GevDeviceForceIP")
                        ).Execute()
                        return True
                    finally:
                        del cam
            finally:
                cam_list.Clear()
    finally:
        iface_list.Clear()
    return False


def classify_spinnaker_error(err) -> dict | None:
    """Translate a Spinnaker/PySpin exception (or its string repr) into a
    structured envelope ``{code, level, message, remediation}`` the GUI can
    render. Returns ``None`` for unrecognized errors so the caller can fall
    back to a generic message.

    The remediation steps reference in-GUI buttons rather than raw
    Linux commands.
    """
    text = str(err)
    lower = text.lower()

    if "gevieee1588datasetlatch" in lower:
        return {
            "code": "ptp_node_not_writable",
            "level": "error",
            "message": "PTP/IEEE1588 sync node is not writable on a camera.",
            "remediation": [
                "This typically happens if a camera was unplugged after init.",
                "Click 'Reset Cameras' on the main page.",
                "If the issue persists, unplug and re-plug the affected camera, then click Restart acquisition.",
            ],
        }
    if "linemode" in lower and "not writable" in lower:
        return {
            "code": "gpio_linemode_rejected",
            "level": "error",
            "message": "Camera rejected the GPIO line-mode configuration.",
            "remediation": [
                "Click 'Reset Cameras' on the main page.",
                "If the issue persists, click Restart acquisition.",
            ],
        }
    if "wrong subnet" in lower or "incompatible device" in lower:
        return {
            "code": "camera_wrong_subnet",
            "level": "error",
            "message": "A camera is on the wrong subnet.",
            "remediation": [
                "Click 'Force IP' on the camera row in Diagnostics.",
                "If the camera doesn't appear in Diagnostics, run `make reset`.",
            ],
        }
    if "deviceserialnumber" in lower and "not readable" in lower:
        return {
            "code": "camera_handle_invalid",
            "level": "error",
            "message": "A camera handle stopped responding to basic reads.",
            "remediation": [
                "Click 'Restart acquisition' on the Diagnostics tab.",
                "If the issue persists, click 'Reset Cameras' on the main page.",
            ],
        }
    if "nonetype" in lower and "getinterfaces" in lower:
        return {
            "code": "pyspin_system_uninitialized",
            "level": "error",
            "message": "The Spinnaker system handle is uninitialized.",
            "remediation": [
                "Click 'Restart acquisition' on the Diagnostics tab.",
                "If the issue persists, restart the acquisition application (`make run`).",
                "If still failing after that, reboot the acquisition laptop.",
            ],
        }
    return None


class _RecorderInterfaceEventHandler(PySpin.InterfaceEventHandler):
    """Fires diagnostic envelopes when a camera arrives or is removed from
    the GigE interface the recorder is using.

    Cleaner primary signal than the reactive ``-1002`` error catch in
    ``acquire_frames``: the SDK calls these methods immediately on cable
    disconnect/reconnect, before the dead handle starts spamming errors.
    """

    def __init__(self, recorder: "FlirRecorder", interface_id: str):
        super().__init__()
        self._recorder = recorder
        self._interface_id = interface_id

    @staticmethod
    def _read_serial(camera) -> str:
        try:
            nodemap = camera.GetTLDeviceNodeMap()
            node = PySpin.CStringPtr(nodemap.GetNode("DeviceSerialNumber"))
            if PySpin.IsReadable(node):
                return node.GetValue()
        except Exception:  # noqa: BLE001
            pass
        return ""

    def OnDeviceArrival(self, camera) -> None:
        serial = self._read_serial(camera)
        if not serial:
            return
        self._recorder._fire_diagnostic_once(
            camera_serial=serial,
            code="camera_reconnected",
            level="ok",
            message=(
                f"Camera {serial} reconnected on {self._interface_id}. "
                "Click Restart acquisition to bring it back into the rig."
            ),
            details={"interface": self._interface_id},
        )

    def OnDeviceRemoval(self, camera) -> None:
        serial = self._read_serial(camera)
        if not serial:
            return
        self._recorder._fire_diagnostic_once(
            camera_serial=serial,
            code="camera_disconnected",
            level="error",
            message=(
                f"Camera {serial} was removed from {self._interface_id}. "
                "Check the cable and power."
            ),
            details={"interface": self._interface_id},
        )


def init_camera(
    c: Camera,
    jumbo_packet: bool = True,
    triggering: bool = True,
    throughput_limit: int = 125000000,
    resend_enable: bool = False,
    binning: int = 1,
    exposure_time: int = 15000,
    gpio_settings: dict = {},
    chunk_data: list = [],
    camera_info: dict = {},
):
    """
    Initialize camera with settings for recording

        Args:
            c (Camera): Camera object
            jumbo_packet (bool): Enable jumbo packets
            triggering (bool): Enable network triggering for start
            throughput_limit (int): Throughput limit for camera.
            resend_enable (bool): Enable packet resend
            binning (int): Factor by which the image resolution is reduced
            exposure_time (int): Exposure time in microseconds
            gpio_settings (dict): Dictionary of GPIO settings
            chunk_data (list): List of chunk data to be enabled

        Throughput should be limited for multiple cameras but reduces frame rate. Can use 125000000 for maximum
        frame rate or 85000000 when using more cameras with a 10GigE switch.
    """

    # Initialize each available camera
    c.init()

    print(f"Initializing {c.DeviceSerialNumber}")

    # Resetting binning to 1 to allow for maximum frame size
    c.BinningHorizontal = 1
    c.BinningVertical = 1

    # Ensuring height and width are set to maximum
    c.Width = c.WidthMax
    c.Height = c.HeightMax

    c.ReverseX = False
    c.ReverseY = False

    if camera_info:
        if "flip_image" in camera_info[int(c.DeviceSerialNumber)]:
            flip_image = camera_info[int(c.DeviceSerialNumber)]["flip_image"]

            if flip_image:
                print(f"Flipping image for camera {c.DeviceSerialNumber}")
                c.ReverseX = True
                c.ReverseY = True

    # Now applying desired binning to maximum frame size
    c.BinningHorizontal = binning
    c.BinningVertical = binning

    # use a fixed exposure time to ensure good synchronization. also want to keep this relatively
    # low to reduce blur while obtaining sufficient light
    c.ExposureAuto = "Off"
    c.ExposureTime = exposure_time

    # let the auto gain match the brightness across images as much as possible
    c.GainAuto = "Continuous"
    # c.Gain = 10

    # c.ImageCompressionMode = "Off"  # Lossless might get frame rate up but not working currently
    # c.IspEnable = True  # if trying to adjust the color transformations  this is needed

    if jumbo_packet:
        c.GevSCPSPacketSize = 9000
    else:
        c.GevSCPSPacketSize = 1500

    # c.DeviceLinkThroughputLimit = throughput_limit #94371840 # 106954752 #
    c.GevSCPD = 25000

    line0 = gpio_settings["line0"]
    # line1 = gpio_settings['line1'] line1 currently unused
    line2 = gpio_settings["line2"]
    line3 = gpio_settings["line3"]

    if line2 == "3V3_Enable":
        c.LineSelector = "Line2"
        c.LineMode = "Output"
    else:
        if line2 != "Off":
            print(f"{line2} is not valid for line2. Setting to 'Off'")

    if chunk_data:
        c.ChunkModeActive = True
        for chunk_var in chunk_data:
            c.ChunkSelector = chunk_var
            c.ChunkEnable = True

    if triggering:
        # set up masks for triggering
        c.ActionDeviceKey = 0
        c.ActionGroupKey = 1
        c.ActionGroupMask = 1

        # Check the gpio settings
        if line0 == "ArduinoTrigger":
            c.TriggerMode = "Off"
            c.TriggerSelector = "FrameStart"
            c.TriggerSource = "Line0"
            c.TriggerActivation = "RisingEdge"
            c.TriggerOverlap = "ReadOut"
            c.TriggerMode = "On"
        else:
            if line0 != "Off":
                print(f"{line0} is not valid for line0. Setting to 'Off'")
            c.TriggerMode = "Off"
            c.TriggerSelector = "AcquisitionStart"  # Need to select AcquisitionStart for real time clock
            c.TriggerSource = "Action0"
            c.TriggerMode = "On"

        if line3 == "SerialOn":
            c.SerialPortSelector = "SerialPort0"
            c.SerialPortSource = "Line3"
            c.SerialPortBaudRate = "Baud115200"
            c.SerialPortDataBits = 8
            c.SerialPortStopBits = "Bits1"
            c.SerialPortParity = "None"
        else:
            if line3 != "Off":
                print(f"{line3} is not valid for line3. Setting to 'Off'")


def write_image_queue(
    vid_file: str,
    image_queue: Queue,
    serial,
    pixel_format: str,
    acquisition_fps: float,
    acquisition_type: str,
    video_segment_len: int,
):
    """
    Write images from the queue to a video file

    Args:
        vid_file (str): Path to video file
        image_queue (Queue): Queue to read images from
        serial (str): Camera serial number
        pixel_format (str): Pixel format of the camera
        acquisition_fps (float): Frame rate of camera in Hz
        acquisition_type (str): Type of acquisition (continuous or max_frames)
        video_segment_len (int): Number of frames to write to each video file

    Filename is determined by the vid_file and time_str. The serial number is appended to the end of the filename.

    This is expected to be called from a standalone thread and will automatically terminate when the image_queue is empty.
    """

    timestamps = []
    real_times = []

    out_video = None

    for frame_num, frame in enumerate(iter(image_queue.get, None)):
        if frame is None:
            break

        timestamps.append(frame["timestamps"])
        real_times.append(frame["real_times"])

        im = frame["im"]

        if pixel_format == "BayerRG8":
            im = cv2.cvtColor(im, cv2.COLOR_BAYER_RG2RGB)
        elif pixel_format == "BayerBG8":
            im = cv2.cvtColor(im, cv2.COLOR_BAYER_BG2RGB)

        # need to collect two frames to track the FPS
        if out_video is None and len(real_times) == 1:
            last_im = im

        elif out_video is None and len(real_times) > 1:
            # Get the video file for the current frame
            base_filename = frame["base_filename"]
            vid_file = base_filename + f".{serial}.mp4"

            tqdm.write(f"Writing FPS: {acquisition_fps}")

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")

            if pixel_format == "Mono8":
                out_video = cv2.VideoWriter(
                    vid_file,
                    fourcc,
                    acquisition_fps,
                    (im.shape[1], im.shape[0]),
                    isColor=False,
                )
            else:
                out_video = cv2.VideoWriter(
                    vid_file, fourcc, acquisition_fps, (im.shape[1], im.shape[0])
                )
            out_video.write(last_im)

        else:
            # Check if the base_filename passed is the same as the previous one
            # This means we are still writing to the same video file
            if frame["base_filename"] != base_filename:
                # This means a new file should be started
                # release the previous video file
                out_video.release()

                timestamps = [frame["timestamps"]]
                real_times = [frame["real_times"]]

                base_filename = frame["base_filename"]
                # Get the video file for the current frame
                vid_file = base_filename + f".{serial}.mp4"

                tqdm.write(f"Writing FPS: {acquisition_fps}")

                fourcc = cv2.VideoWriter_fourcc(*"mp4v")

                if pixel_format == "Mono8":
                    out_video = cv2.VideoWriter(
                        vid_file,
                        fourcc,
                        acquisition_fps,
                        (im.shape[1], im.shape[0]),
                        isColor=False,
                    )
                else:
                    out_video = cv2.VideoWriter(
                        vid_file, fourcc, acquisition_fps, (im.shape[1], im.shape[0])
                    )

            out_video.write(im)

        image_queue.task_done()

    out_video.release()

    # average frame time from ns to s
    ts = np.asarray(timestamps)
    delta = np.mean(np.diff(ts, axis=0)) * 1e-9
    fps = 1.0 / delta

    print(f"{serial}: Finished writing images. Final fps: {fps}")

    # indicate the last None event is handled
    image_queue.task_done()


def calculate_timespread_drift(timestamps, camera_serials: list[str] | None = None):
    # Calculating metrics to determine drift
    ts = pd.DataFrame(timestamps)

    # interpolating any timestamps that are 0s
    ts.replace(0, np.nan, inplace=True)
    ts.interpolate(
        method="linear", axis=0, limit=1, limit_direction="both", inplace=True
    )
    initial_ts = ts.iloc[0, 0]
    dt = (ts - initial_ts) / 1e9
    spread = dt.max(axis=1) - dt.min(axis=1)

    ts["std"] = ts.std(axis=1) / 1e6
    max_spread_ms = np.max(spread) * 1000

    if np.all(spread < 1e-6):
        print("Timestamps well aligned and clean")
    else:
        print(f"Timestamps showed a maximum spread of {max_spread_ms} ms")
        if camera_serials is not None and max_spread_ms > 5.0:
            ts_raw = pd.DataFrame(timestamps).replace(0, np.nan)
            ts_raw.interpolate(
                method="linear", axis=0, limit=1, limit_direction="both", inplace=True
            )
            ref = ts_raw.iloc[:, 0]
            for col_idx in range(ts_raw.shape[1]):
                cam_delta = (ts_raw.iloc[:, col_idx] - ref).abs() / 1e6
                cam_max = cam_delta.max()
                if cam_max > max_spread_ms * 0.9:
                    ts_excl = ts_raw.drop(columns=col_idx)
                    dt_excl = (ts_excl - ts_excl.iloc[0, 0]) / 1e9
                    spread_excl = dt_excl.max(axis=1) - dt_excl.min(axis=1)
                    filtered_ms = np.max(spread_excl) * 1000
                    serial = (
                        camera_serials[col_idx]
                        if col_idx < len(camera_serials)
                        else f"col{col_idx}"
                    )
                    print(
                        f"  \u21b3 Camera {serial} PTP jump detected. "
                        f"Excl. outlier: max spread {filtered_ms:.3f} ms"
                    )
                    break
        print(f"Timestamp standard deviation {ts['std'].max() - ts['std'].min()} ms")

    # if max is nan or infinity, set to -1
    if np.isnan(max_spread_ms) or np.isinf(max_spread_ms):
        max_spread_ms = -1

    return max_spread_ms


def write_metadata_queue(
    json_queue: Queue, records_queue: Queue, json_file: str, config_metadata: dict
):
    """
    Write metadata from the queue to a json file

    Args:
        json_queue (Queue): Queue to read metadata from
        json_file (str): Path to json file

    This is expected to be called from a standalone thread and will automatically terminate when the json_queue is empty.
    """

    current_filename = json_file

    local_times = []

    chunk_data = config_metadata["chunk_data"]
    serial_enabled = config_metadata.get("serial_enabled", False)

    json_data = {}
    json_data["real_times"] = []
    json_data["timestamps"] = []
    json_data["frame_id"] = []
    json_data["sync_wait_cycles"] = []
    json_data["queue_depths"] = []
    json_data["frame_id_cross_delta"] = []
    json_data["sync_bottleneck_cameras"] = []

    if chunk_data:
        json_data["frame_id_abs"] = []
    if serial_enabled:
        json_data["chunk_serial_data"] = []
        json_data["serial_msg"] = []

    bad_frame = 0

    def _print_ptp_jump_summary(config_metadata: dict) -> None:
        ptp_jumps = config_metadata.get("ptp_jump_events", [])
        if ptp_jumps:
            print(f"  PTP timestamp jumps detected ({len(ptp_jumps)}):")
            for jump in ptp_jumps:
                print(
                    f"    Camera {jump['camera_serial']}: "
                    f"frame {jump['frame_idx']}, {jump['direction']} {jump['jump_ms']:+.1f}ms"
                )

    def _print_trial_skips(config_metadata: dict) -> list[dict]:
        trial_skips = config_metadata.get("frame_skip_events", [])
        if trial_skips:
            print(f"  Frame skips detected ({len(trial_skips)}):")
            for skip in trial_skips:
                status = "recovered" if skip["recovered"] else "NOT recovered"
                print(
                    f"    Camera {skip['camera_serial']}: "
                    f"frame {skip['frame_idx']}, gap={skip['gap_size']} ({status})"
                )
        return trial_skips

    def _add_diagnostic_metadata(json_data: dict, config_metadata: dict) -> None:
        json_data["diagnostics_version"] = 2
        if "camera_error_counters" in config_metadata:
            json_data["camera_error_summary"] = config_metadata["camera_error_counters"]
        if "camera_stream_stats" in config_metadata:
            json_data["camera_stream_stats"] = config_metadata["camera_stream_stats"]

        diagnostic_metadata_keys = [
            "system_snapshots",
            "ptp_offset_start",
            "ptp_offset_end",
            "camera_temperature_start",
            "camera_temperature_end",
            "timespread_alerts",
            "sync_timeout_events",
            "frame_skip_events",
            "ptp_jump_events",
        ]
        for key in diagnostic_metadata_keys:
            if key in config_metadata:
                json_data[key] = config_metadata[key]

    def _compact_json_data(json_data: dict) -> dict:
        """Remove per-frame arrays that contain only placeholder values to reduce JSON size."""
        # frame_id_cross_delta: all-zero means perfect sync (no drift)
        if "frame_id_cross_delta" in json_data and json_data["frame_id_cross_delta"]:
            if all(
                all(v == 0 for v in fd.values())
                for fd in json_data["frame_id_cross_delta"]
            ):
                del json_data["frame_id_cross_delta"]
        # sync_bottleneck_cameras: omit if all empty (no waits occurred)
        if "sync_bottleneck_cameras" in json_data:
            if all(not cams for cams in json_data["sync_bottleneck_cameras"]):
                del json_data["sync_bottleneck_cameras"]
        # sync_wait_cycles: omit if all zero
        if "sync_wait_cycles" in json_data:
            if all(w == 0 for w in json_data["sync_wait_cycles"]):
                del json_data["sync_wait_cycles"]
        return json_data

    def _append_diagnostics(json_data: dict, frame: dict) -> None:
        if "sync_wait_cycles" in frame:
            json_data["sync_wait_cycles"].append(frame["sync_wait_cycles"])
            json_data["queue_depths"].append(frame["queue_depths"])
            json_data["frame_id_cross_delta"].append(frame["frame_id_cross_delta"])
            json_data["sync_bottleneck_cameras"].append(
                frame["sync_bottleneck_cameras"]
            )

    for frame_num, frame in enumerate(iter(json_queue.get, None)):
        if frame is None:
            break

        if "first_bad_frame" in frame:
            bad_frame = frame["first_bad_frame"]

        if current_filename != frame["base_filename"]:
            json_file = current_filename + ".json"

            json_data["serials"] = frame["camera_serials"]
            json_data["camera_config_hash"] = config_metadata["camera_config_hash"]
            json_data["camera_info"] = config_metadata["camera_info"]
            json_data["meta_info"] = config_metadata["meta_info"]
            json_data["system_info"] = config_metadata["system_info"]
            json_data["exposure_times"] = frame["exposure_times"]
            json_data["frame_rates_requested"] = frame["frame_rates_requested"]
            json_data["frame_rates_binning"] = frame["frame_rates_binning"]

            if bad_frame != 0:
                json_data["first_bad_frame"] = bad_frame

            _add_diagnostic_metadata(json_data, config_metadata)
            _compact_json_data(json_data)

            with open(json_file, "w") as f:
                json.dump(json_data, f)
                f.write("\n")

            max_timespread = calculate_timespread_drift(
                json_data["timestamps"], camera_serials=json_data.get("serials")
            )
            _print_ptp_jump_summary(config_metadata)
            trial_skips = _print_trial_skips(config_metadata)

            records_queue.put(
                {
                    "filename": current_filename,
                    "timestamp_spread": max_timespread,
                    "recording_timestamp": local_times[0],
                    # Wall-clock span of the synced frames in this file (#25); the
                    # per-frame camera frame_rates arrays are not trustworthy here.
                    "duration": (local_times[-1] - local_times[0]).total_seconds(),
                    "frame_skip_count": len(trial_skips),
                }
            )

            current_filename = frame["base_filename"]

            json_data = {}
            json_data["real_times"] = [frame["real_times"]]
            local_times = [frame["local_times"]]
            json_data["timestamps"] = [frame["timestamps"]]
            json_data["frame_id"] = [frame["frame_id"]]
            json_data["sync_wait_cycles"] = []
            json_data["queue_depths"] = []
            json_data["frame_id_cross_delta"] = []
            json_data["sync_bottleneck_cameras"] = []

            if chunk_data:
                json_data["frame_id_abs"] = [frame["frame_id_abs"]]
            if serial_enabled:
                json_data["chunk_serial_data"] = [frame["chunk_serial_data"]]
                json_data["serial_msg"] = [frame["serial_msg"]]

            _append_diagnostics(json_data, frame)

        else:
            json_data["real_times"].append(frame["real_times"])
            local_times.append(frame["local_times"])
            json_data["timestamps"].append(frame["timestamps"])
            json_data["frame_id"].append(frame["frame_id"])

            if chunk_data:
                json_data["frame_id_abs"].append(frame["frame_id_abs"])
            if serial_enabled:
                json_data["chunk_serial_data"].append(frame["chunk_serial_data"])
                json_data["serial_msg"].append(frame["serial_msg"])

            _append_diagnostics(json_data, frame)

        json_queue.task_done()

    json_file = current_filename + ".json"

    json_data["serials"] = frame["camera_serials"]
    json_data["camera_config_hash"] = config_metadata["camera_config_hash"]
    json_data["camera_info"] = config_metadata["camera_info"]
    json_data["meta_info"] = config_metadata["meta_info"]
    json_data["system_info"] = config_metadata["system_info"]
    json_data["exposure_times"] = frame["exposure_times"]
    json_data["frame_rates_requested"] = frame["frame_rates_requested"]
    json_data["frame_rates_binning"] = frame["frame_rates_binning"]

    if bad_frame != 0:
        json_data["first_bad_frame"] = bad_frame

    _add_diagnostic_metadata(json_data, config_metadata)
    _compact_json_data(json_data)

    with open(json_file, "w") as f:
        json.dump(json_data, f)
        f.write("\n")

    max_timespread = calculate_timespread_drift(
        json_data["timestamps"], camera_serials=json_data.get("serials")
    )

    _print_ptp_jump_summary(config_metadata)
    trial_skips = _print_trial_skips(config_metadata)

    records_queue.put(
        {
            "filename": current_filename,
            "timestamp_spread": max_timespread,
            "recording_timestamp": local_times[0],
            "duration": (local_times[-1] - local_times[0]).total_seconds(),
            "frame_skip_count": len(trial_skips),
        }
    )

    json_queue.task_done()


class FlirRecorder:
    def __init__(
        self,
        status_callback: Callable[[str], None] = None,
        diagnostics_callback: Callable[[dict], None] | None = None,
    ):
        self._get_pyspin_system()

        # Set up thread safe semaphore to stop recording from a different thread
        self.stop_recording = threading.Event()
        self.stop_frame_set = threading.Event()

        # Set up thread safe counter for frame count
        self.frame_counter_lock = threading.Lock()
        self.stop_frame = 0

        self.preview_callback = None
        self.cams = []
        self.image_queue_dict = {}
        self.config_file = None
        self.iface = None
        self.excluded_serials: set[str] = set()
        self.status_callback = status_callback

        # Edge-fired diagnostic envelopes from the acquisition workers. Each
        # (camera_serial, error_code) tuple fires the callback exactly once
        # per session — re-occurrences are collapsed into the existing
        # rate-limited tqdm.write so the GUI doesn't get flooded but the
        # operator still sees something on the very first failure.
        self.diagnostics_callback = diagnostics_callback
        self._diagnostics_fired: set[tuple[str, str]] = set()
        self._diagnostics_fired_lock = threading.Lock()

        # PySpin requires us to hold refs to event handlers — without these
        # the handler gets GC'd and the callbacks silently stop firing.
        self._event_handlers: list = []

        # Salt mixed into get_config_hash. Empty until the operator clicks
        # 'Camera moved' mid-session; setting it forces a fresh
        # camera_config_hash on subsequent trials.
        self._config_hash_salt: str = ""

        # Populated by configure_cameras when a YAML is selected. Default
        # None so accessors (bump_config_hash, etc.) can detect the
        # "no config loaded yet" state without an AttributeError.
        self.camera_config = None

        # Number of configure/reset/acquisition operations running. Lets the
        # backend tell a live busy state from one orphaned by a crash.
        self._ops_lock = threading.Lock()
        self._ops_active = 0
        self._camera_dropped_events: list[dict] = []

        self.set_status("Uninitialized")

        self.pixel_format_conversion = {
            "BayerRG8": cv2.COLOR_BAYER_RG2RGB,
            "BayerBG8": cv2.COLOR_BAYER_BG2RGB,
            "Mono8": cv2.COLOR_GRAY2RGB,
        }

    def get_config_hash(self, yaml_content, hash_len=10):
        # Sorting keys to ensure consistent hashing. ``self._config_hash_salt``
        # is mutated by bump_config_hash() when the operator clicks 'Camera
        # moved' — that produces a fresh hash without re-loading the YAML,
        # so DataJoint treats subsequent trials as a new calibration setup.
        file_str = json.dumps(yaml_content, sort_keys=True)
        if self._config_hash_salt:
            file_str = f"{file_str}\nsalt={self._config_hash_salt}"
        encoded_config = file_str.encode("utf-8")

        # Create hash of encoded config file and return
        return hashlib.sha256(encoded_config).hexdigest()[:hash_len]

    def bump_config_hash(self, reason: str | None = None) -> str:
        """Rotate ``self._config_hash_salt`` so the next ``get_config_hash``
        returns a different value. Used when the operator reports a camera
        was physically bumped or the rig was moved mid-session — future
        trials need to record under a fresh ``camera_config_hash`` so
        DataJoint creates a separate calibration entry. Returns the new
        effective hash for confirmation.
        """
        import secrets
        self._config_hash_salt = secrets.token_hex(8)
        new_hash = (
            self.get_config_hash(self.camera_config) if self.camera_config else "?"
        )
        print(
            f"[config_hash] bumped salt (reason={reason!r}); new hash={new_hash}"
        )
        return new_hash

    def get_salt(self) -> str:
        """Current config_hash_salt. Empty string means no rig bump has
        happened yet (or the salt was cleared)."""
        return self._config_hash_salt

    def set_salt(self, salt: str) -> None:
        """Restore the config_hash_salt from external storage (typically a
        session-scoped sidecar file maintained by the backend). Empty
        string clears it back to the pre-bump default.
        """
        self._config_hash_salt = salt

    def get_detailed_processor_info(self):
        cpu_info = ""

        try:
            with open("/proc/cpuinfo", "r") as f:
                for line in f:
                    if "model name" in line:
                        cpu_info = line.split(":")[1].strip()
                        break
        except:
            cpu_info = "CPU information not available for this system"

        return cpu_info

    def get_system_info(self):
        info = {
            "system": platform.system(),
            "hostname": platform.node(),
            "release": platform.release(),
            "version": platform.version(),
            "architecture": platform.machine(),
            "processor": self.get_detailed_processor_info(),
        }

        return info

    def _get_pyspin_system(self):
        # use this to ensure both calls with simple pyspin and locally use the same references
        simple_pyspin.list_cameras()
        self.system = simple_pyspin._SYSTEM  # PySpin.System.GetInstance()

    def get_acquisition_status(self):
        return self.status

    def set_status(self, status):
        print("setting status: ", status)
        self.status = status
        if self.status_callback is not None:
            self.status_callback(status)

    # Class defaults so recorders built without __init__ (tests) still work.
    _ops_lock = threading.Lock()
    _ops_active = 0
    _camera_dropped_events: list = []

    def begin_operation(self) -> None:
        """Mark a PySpin operation (configure, reset, acquisition) as running."""
        with self._ops_lock:
            self._ops_active += 1

    def end_operation(self) -> None:
        with self._ops_lock:
            self._ops_active = max(0, self._ops_active - 1)

    def operation_in_progress(self) -> bool:
        """True while configure_cameras, reset_cameras or an acquisition runs."""
        with self._ops_lock:
            return self._ops_active > 0

    def _status_after_failure(self) -> str:
        return "Idle" if self.cams else "Uninitialized"

    def _rollback_failed_configure(self, error: BaseException) -> None:
        """Leave a clean, non-busy state after configure_cameras failed part way:
        close whatever was opened and report Uninitialized."""
        print(f"configure_cameras failed ({type(error).__name__}: {error}); rolling back")
        try:
            self.reset()
        except Exception as e:  # noqa: BLE001
            print(f"rollback reset after failed configure raised (continuing): {e}")
            self.cams = []
        self.set_status("Uninitialized")

    def _rollback_failed_acquisition(self, error: BaseException) -> None:
        """Stop streaming and return to a non-busy state after start_acquisition failed."""
        print(f"start_acquisition failed ({type(error).__name__}: {error}); rolling back")
        self.stop_recording.clear()
        self.stop_frame_set.clear()
        monitor = getattr(self, "_system_monitor", None)
        if monitor is not None:
            try:
                monitor.stop()
            except Exception as e:  # noqa: BLE001
                print(f"system monitor stop raised (continuing): {e}")
            self._system_monitor = None
        for c in list(self.cams):
            try:
                c.stop()
            except Exception as e:  # noqa: BLE001
                print(f"camera stop during rollback raised (continuing): {e}")
        if self.preview_callback:
            try:
                self.preview_callback(None)
            except Exception as e:  # noqa: BLE001
                print(f"preview callback during rollback raised (continuing): {e}")
        self.set_status(self._status_after_failure())

    def set_progress(self, progress):
        if self.status_callback is not None:
            self.status_callback(self.status, progress=progress)

    def _fire_diagnostic_once(
        self,
        camera_serial: str,
        code: str,
        level: str,
        message: str,
        details: dict | None = None,
        remediation: list[str] | None = None,
    ) -> None:
        """Fire ``diagnostics_callback`` exactly once per (camera, code) per
        session, then suppress subsequent calls. The acquisition workers
        call this from a tight error loop — without dedup, the callback
        would flood the asyncio queue. The throttled tqdm.write print is
        unaffected and continues to summarize re-occurrences.
        """
        if self.diagnostics_callback is None:
            return
        key = (camera_serial, code)
        with self._diagnostics_fired_lock:
            if key in self._diagnostics_fired:
                return
            self._diagnostics_fired.add(key)
        envelope = {
            "level": level,
            "code": code,
            "message": message,
            "details": {"serial": camera_serial, **(details or {})},
        }
        if remediation:
            envelope["remediation"] = remediation
        try:
            self.diagnostics_callback(envelope)
        except Exception as e:  # noqa: BLE001
            # The callback is best-effort: it must not break acquisition.
            print(f"[diagnostics_callback] {camera_serial}/{code} raised: {e}")

    def _register_interface_events(self) -> None:
        """Subscribe to PySpin device arrival/removal on the active interface."""
        if self.iface is None:
            return
        try:
            interface_id = (
                self.iface.TLInterface.InterfaceID.GetValue()
                if PySpin.IsReadable(self.iface.TLInterface.InterfaceID)
                else "unknown"
            )
        except Exception:  # noqa: BLE001
            interface_id = "unknown"
        handler = _RecorderInterfaceEventHandler(self, interface_id)
        try:
            self.iface.RegisterEventHandler(handler)
        except Exception as e:  # noqa: BLE001
            print(f"[event_handler] failed to register on {interface_id}: {e}")
            return
        self._event_handlers.append((self.iface, handler))

    def _unregister_interface_events(self) -> None:
        """Detach all registered handlers. Called from close()."""
        for iface, handler in self._event_handlers:
            try:
                iface.UnregisterEventHandler(handler)
            except Exception as e:  # noqa: BLE001
                print(f"[event_handler] failed to unregister: {e}")
        self._event_handlers = []

    def check_queue_sizes(self, queue_dict):
        for name, q in queue_dict.items():
            print(name, q.qsize())

    async def synchronize_cameras(self):
        if not all([c.GevIEEE1588 for c in self.cams]):
            self.set_status("Synchronizing")

            print("Cameras not synchronized. Enabling IEEE1588 (takes 10 seconds)")
            for c in self.cams:
                c.GevIEEE1588 = True

            await asyncio.sleep(10)

        self.set_status("Synchronized")

    async def configure_cameras(
        self, config_file: str = None, num_cams: int = None, trigger: bool = True
    ) -> Awaitable[List[CameraStatus]]:
        """
        Configure cameras for recording

        Args:
            config_file (str): Path to config file
            num_cams (int): Number of cameras to configure (if not using config file)
            trigger (bool): Enable network synchronized triggering
        """

        # Validate the request before any status change: a missing or broken
        # YAML must not strand the recorder in "Configuring" (issue #148).
        if config_file:
            camera_config = load_camera_config(config_file)
        else:
            assert num_cams is not None, (
                "Must provide number of cameras if no config file is provided"
            )
            camera_config = None

        self.begin_operation()
        try:
            # Flip status before any PySpin work so HealthIdlePoller's skip
            # predicate covers init_camera's enumeration race window.
            self.set_status("Configuring")
            try:
                await self._configure_cameras(config_file, camera_config, num_cams, trigger)
            except BaseException as e:
                self._rollback_failed_configure(e)
                raise
        finally:
            self.end_operation()

    async def _configure_cameras(
        self, config_file: str | None, camera_config: dict | None, num_cams, trigger: bool
    ) -> None:
        self.config_file = config_file

        iface_list = self.system.GetInterfaces()

        if config_file:
            self.camera_config = camera_config

            # Drop operator-excluded cameras from both camera_info (so
            # downstream code doesn't expect frames from them) and the
            # requested_cameras list (so they're never Init'd).
            if self.excluded_serials:
                self.camera_config["camera-info"] = {
                    k: v
                    for k, v in self.camera_config["camera-info"].items()
                    if str(k) not in self.excluded_serials
                }

            # Updating interface_cameras if a config file is passed
            # with the camera IDs passed
            requested_cameras = list(self.camera_config["camera-info"].keys())
        else:
            requested_cameras = num_cams
            self.camera_config = {}

        print(f"Requested cameras: {requested_cameras}")

        # Identify the interface we are going to send a command for synchronous recording
        iface = None
        for i, current_iface in enumerate(iface_list):
            selected_cams = select_interface(current_iface, requested_cameras)

            # If the value returned from select_interface is not None,
            # select the current interface
            if selected_cams is not None:
                # Break out of the loop after finding the interface and cameras
                break

        print(
            f"Using interface {i} with {selected_cams} cameras. In use: {current_iface.IsCameraInUse()}"
        )

        iface_list.Clear()

        # Confirm that cameras were found on an interface
        assert current_iface is not None, "Unable to find valid interface."
        self.iface = current_iface
        self.iface_cameras = selected_cams

        self.trigger = trigger

        # PySpin InterfaceEventHandler registration is intentionally
        # disabled: registering a handler appears to leak a C++ ref to
        # the interface that survives UnregisterEventHandler, causing
        # `terminate called ... [-1004] Can't clear interface` on
        # subsequent reset_cameras. Camera-disconnect detection currently
        # relies on acquire_frames' -1002/-1012 catch path.
        # self._register_interface_events()

        self.iface.TLInterface.GevActionDeviceKey.SetValue(0)
        self.iface.TLInterface.GevActionGroupKey.SetValue(1)
        self.iface.TLInterface.GevActionGroupMask.SetValue(1)

        if type(self.iface_cameras) is int:
            self.cams = [Camera(i, lock=True) for i in range(self.iface_cameras)]
        else:
            # if config is passed then use the config list
            # of cameras to select
            self.cams = [Camera(i, lock=True) for i in self.iface_cameras]

        if self.camera_config:
            print(self.camera_config)
            # Parse additional parameters from the config file
            exposure_time = self.camera_config["acquisition-settings"]["exposure_time"]
            frame_rate = self.camera_config["acquisition-settings"]["frame_rate"]
            self.gpio_settings = self.camera_config["gpio-settings"]
            self.chunk_data = self.camera_config["acquisition-settings"]["chunk_data"]
            self.camera_info = self.camera_config["camera-info"]

            if self.chunk_data:
                print(
                    f"Extracting the following variables from chunk data: {self.chunk_data}"
                )

        else:
            # If no config file is passed, use default values
            exposure_time = 15000
            frame_rate = 30
            self.gpio_settings = {"line0": "Off", "line2": "Off", "line3": "Off"}
            self.chunk_data = []
            self.camera_info = {}

        self.serial_enabled = self.gpio_settings.get("line3") == "SerialOn"

        # Updating the binning needed to run at 60 Hz.
        # TODO: make this check more robust in the future
        if frame_rate == 60:
            binning = 2
        else:
            binning = 1

        config_params = {
            "jumbo_packet": True,
            "triggering": self.trigger,
            "resend_enable": False,
            "binning": binning,
            "exposure_time": exposure_time,
            "gpio_settings": self.gpio_settings,
            "chunk_data": self.chunk_data,
            "camera_info": self.camera_info,
        }

        with concurrent.futures.ThreadPoolExecutor(
            max_workers=len(self.cams)
        ) as executor:
            try:
                list(executor.map(lambda c: init_camera(c, **config_params), self.cams))
            except Exception as init_err:
                # Classify before re-raising so the GUI sees the right
                # remediation steps. Backend's _reset_and_configure
                # catches the re-raised exception and broadcasts a
                # generic reconfigure_failed envelope as a fallback.
                classified = classify_spinnaker_error(init_err)
                if classified is not None:
                    self._fire_diagnostic_once(
                        camera_serial="?",
                        code=classified["code"],
                        level=classified["level"],
                        message=classified["message"],
                        remediation=classified["remediation"],
                        details={"spinnaker_error": str(init_err)},
                    )
                raise

        await self.synchronize_cameras()

        self.cams.sort(key=lambda x: x.DeviceSerialNumber)

        # Get the pixel format for each camera
        pixel_formats = [c.PixelFormat for c in self.cams]

        unrecognized = [
            pf for pf in pixel_formats if pf not in self.pixel_format_conversion
        ]
        # Ensure the pixel format is present in pixel_format_conversion
        assert not unrecognized, f"Unrecognized pixel format(s): {unrecognized}"

        self.set_status("Idle")

    async def get_camera_status(self) -> List[CameraStatus]:
        # Per-camera try/except so one dead handle (e.g. wrong-subnet camera
        # whose DeviceSerialNumber isn't readable) doesn't crash the entire
        # status endpoint with a 500. The arrival/removal event handler
        # should normally have already dropped the camera; this is the
        # defense-in-depth path for cases the handler can't observe.
        status: List[CameraStatus] = []
        for c in self.cams:
            try:
                cs = CameraStatus(
                    SerialNumber=c.DeviceSerialNumber,
                    Status="Initialized",
                    PixelFormat=c.PixelFormat,
                    BinningHorizontal=c.BinningHorizontal,
                    BinningVertical=c.BinningVertical,
                    Width=c.Width,
                    Height=c.Height,
                )
            except Exception as e:  # noqa: BLE001
                self._fire_diagnostic_once(
                    camera_serial="?",
                    code="camera_status_unreadable",
                    level="warn",
                    message=(
                        "A camera handle did not respond to a basic status "
                        f"read: {e}. Try Restart acquisition."
                    ),
                )
                continue
            status.append(cs)

        for c in self.cams:
            try:
                c.GevIEEE1588DataSetLatch()
                offset = c.GevIEEE1588OffsetFromMasterLatched
                serial = c.DeviceSerialNumber
            except Exception:  # noqa: BLE001
                continue
            for cs in status:
                if cs.SerialNumber == serial:
                    cs.SyncOffset = offset

        status.sort(key=lambda x: x.SerialNumber)

        return status

    def _prepare_config_metadata(self, max_frames: int) -> dict:
        """Prepare configuration metadata."""
        if self.camera_config:
            self.acquisition_type = self.camera_config["acquisition-type"]

            if self.acquisition_type == "continuous":
                self.video_segment_len = self.camera_config["acquisition-settings"][
                    "video_segment_len"
                ]
            else:
                self.video_segment_len = max_frames

            return {
                "meta_info": self.camera_config["meta-info"],
                "camera_info": self.camera_config["camera-info"],
                "camera_config_hash": self.get_config_hash(self.camera_config),
                "acquisition_type": self.acquisition_type,
                "video_segment_len": self.video_segment_len,
                "system_info": self.get_system_info(),
                "chunk_data": self.chunk_data,
                "serial_enabled": self.serial_enabled,
            }

        self.acquisition_type = "max_frames"
        self.video_segment_len = max_frames

        return {
            "meta_info": "No Config",
            "camera_info": [c.DeviceSerialNumber for c in self.cams],
            "exposure_times": [15000] * len(self.cams),
            "frame_rate_requested": [30] * len(self.cams),
            "camera_config_hash": None,
            "acquisition_type": "max_frames",
            "video_segment_len": max_frames,
            "system_info": self.get_system_info(),
            "chunk_data": self.chunk_data,
            "serial_enabled": self.serial_enabled,
        }

    def update_filename(self, current_filename):
        base_name = current_filename.split("/")[-1]

        # First get the YYYYMMDD_HHMMSS from base_name (which is formatted as {self.video_root}_{YYYYMMDD}_{HHMMSS})
        time_str = "_".join(base_name.split("_")[-2:])

        # Then add the acquisition video segment length / frame_rate to the time_str
        # This is done by converting the time_str to a datetime object, adding the time delta, and then converting it back to a string
        # Get the current datetime object
        time_datetime = datetime.datetime.strptime(time_str, "%Y%m%d_%H%M%S")
        # Calculate the time delta
        time_delta = datetime.timedelta(
            seconds=round(self.video_segment_len / self.acquisition_frame_rate)
        )

        # Add the time delta to the current datetime object
        new_time_datetime = time_datetime + time_delta

        # Convert the new datetime object back to a string
        new_time_str = new_time_datetime.strftime("%Y%m%d_%H%M%S")

        # Then create the new filename by joining the video_root and the new time_str
        new_filename = "_".join([self.video_root, new_time_str])

        new_file = os.path.join(self.video_path, new_filename)

        return new_file

    def update_progress(self, frame_idx, total_frames):
        self.set_progress(frame_idx / total_frames)

        if self.acquisition_type == "continuous":
            # Reset the progress bar after each video segment
            if frame_idx != 0 and frame_idx % total_frames == 0:
                frame_idx = 0

        return frame_idx

    def initialize_frame_metadata(self):
        # Get the current real time
        real_time = datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        local_time = datetime.datetime.now()

        frame_metadata = {"real_times": real_time, "local_times": local_time}

        frame_metadata["timestamps"] = []
        frame_metadata["frame_id"] = []
        frame_metadata["camera_serials"] = []
        frame_metadata["exposure_times"] = []
        frame_metadata["frame_rates_requested"] = []
        frame_metadata["frame_rates_binning"] = []

        if self.chunk_data:
            frame_metadata["frame_id_abs"] = []
        if self.serial_enabled:
            frame_metadata["chunk_serial_data"] = []
            frame_metadata["serial_msg"] = []

        return frame_metadata

    def process_serial_data(self, c):
        serial_msg = []
        frame_count = -1
        if self.gpio_settings["line3"] == "SerialOn":
            # We expect only 5 bytes to be sent
            if c.ChunkSerialDataLength == 5:
                chunk_serial_data = c.ChunkSerialData
                serial_msg = chunk_serial_data
                split_chunk = [ord(c) for c in chunk_serial_data]

                # Reconstruct the current count from the chunk serial data
                frame_count = 0
                for i, b in enumerate(split_chunk):
                    frame_count |= (b & 0x7F) << (7 * i)

        return serial_msg, frame_count

    def _read_ptp_offsets(self) -> dict[str, int]:
        """Read GevIEEE1588OffsetFromMasterLatched for each camera. Skips
        cameras whose handle has been invalidated mid-session rather than
        aborting the whole read.
        """
        offsets: dict[str, int] = {}
        for c in self.cams:
            try:
                serial = c.DeviceSerialNumber
                c.GevIEEE1588DataSetLatch()
                offsets[serial] = c.GevIEEE1588OffsetFromMasterLatched
            except (AttributeError, PySpin.SpinnakerException, CameraError):
                pass
        return offsets

    def _read_camera_temperatures(self) -> dict[str, float]:
        """Read DeviceTemperature for each camera. Skips cameras whose
        handle has been invalidated mid-session (e.g. cable unplug)
        rather than aborting the whole read.
        """
        temps: dict[str, float] = {}
        for c in self.cams:
            try:
                serial = c.DeviceSerialNumber
                temps[serial] = float(c.DeviceTemperature)
            except (AttributeError, PySpin.SpinnakerException, CameraError):
                pass
        return temps

    def _read_camera_stats(self) -> dict[str, dict[str, int]]:
        """Read per-camera stream stats. Skips cameras whose handle has
        been invalidated mid-session rather than aborting the whole read.
        """
        stats: dict[str, dict[str, int]] = {}
        for c in self.cams:
            try:
                serial = c.DeviceSerialNumber
            except (AttributeError, PySpin.SpinnakerException, CameraError):
                continue
            cam_stats: dict[str, int] = {}
            for attr in ["StreamDroppedFrameCount", "TransferQueueOverflowCount"]:
                try:
                    cam_stats[attr] = getattr(c, attr)
                except (AttributeError, PySpin.SpinnakerException, CameraError):
                    pass
            stats[serial] = cam_stats
        return stats

    def increment_frame_counter(self):
        with self.frame_counter_lock:
            self.frame_counter += 1

    def get_frame_count(self):
        with self.frame_counter_lock:
            return self.frame_counter

    def set_stop_frame(self, cleanup_frames):
        self.stop_frame = self.get_frame_count() + cleanup_frames
        self.stop_frame_set.set()
        print("stop_frame", self.stop_frame)

    def start_acquisition(self, *args, **kwargs):
        """Run one acquisition (preview or recording); see _start_acquisition.

        Any exception rolls the recorder back to a non-busy state so a failed
        trial never strands recording_status in "Recording" (issue #148).
        """
        self.begin_operation()
        try:
            return self._start_acquisition(*args, **kwargs)
        except BaseException as e:
            self._rollback_failed_acquisition(e)
            raise
        finally:
            self.end_operation()

    def _start_acquisition(
        self,
        recording_path=None,
        preview_callback: callable = None,
        max_frames: int = 1000,
        diagnostics_level: int = 1,
        timespread_alert_threshold_ms: float = 5.0,
        sync_timeout_s: float = 5.0,
        nic_interface: str | None = None,
        disk_device: str | None = None,
        frame_skip_recovery: bool = True,
    ):
        self.set_status("Recording")
        with self._diagnostics_fired_lock:
            self._diagnostics_fired.clear()

        # Drop any camera handles that went dead between configure_cameras
        # and now (e.g. operator unplugged a camera while the system was
        # idle). Cameras are Init'd at this point, so DeviceSerialNumber
        # is readable on live ones and raises CameraError on dead ones.
        # Without this filter, the image_queue_dict comprehension below
        # crashes start_acquisition with no clean recovery.
        live_cams = []
        for c in self.cams:
            try:
                serial = c.DeviceSerialNumber
            except Exception as e:  # noqa: BLE001
                self._fire_diagnostic_once(
                    camera_serial="?",
                    code="camera_handle_invalid",
                    level="warn",
                    message=(
                        f"A camera handle was dead at start of trial "
                        f"(skipping it): {e}. Click Restart acquisition "
                        "to bring it back in."
                    ),
                )
                continue
            live_cams.append(c)
        if not live_cams:
            raise RuntimeError(
                "No live camera handles at start of trial — every "
                "configured camera appears disconnected."
            )
        self.cams = live_cams
        self._diagnostics_level = diagnostics_level
        self._timespread_alert_threshold_ms = timespread_alert_threshold_ms
        self._sync_timeout_s = sync_timeout_s
        self._timespread_alerts: dict = {
            "count": 0,
            "first_frame": -1,
            "last_frame": -1,
            "max_spread_ms": 0.0,
        }
        self._sync_timeout_events: list[dict] = []
        self._system_monitor = None
        self._frame_skip_recovery = frame_skip_recovery
        self._frame_shape: dict[str, tuple] = {}
        self._frame_dtype: dict[str, np.dtype] = {}
        self._zero_frames: dict[str, np.ndarray] = {}
        self._frame_skip_events: list[dict] = []
        self._ptp_jump_events: list[dict] = []

        self.preview_callback = preview_callback
        self.video_base_file = recording_path

        if self.video_base_file is not None:
            self.video_base_name = self.video_base_file.split("/")[-1]
            self.video_path = "/".join(self.video_base_file.split("/")[:-1])

            # Split the video_base_name to get the root and the date
            # self.video_datetime = "_".join(self.video_base_name.split("_")[-2:])
            self.video_root = "_".join(self.video_base_name.split("_")[:-2])

        config_metadata = self._prepare_config_metadata(max_frames)
        config_metadata["frame_skip_events"] = self._frame_skip_events
        config_metadata["ptp_jump_events"] = self._ptp_jump_events

        # Surface the hash this trial will land under so the operator can
        # verify rig-recalibrate behavior without opening the JSON sidecar.
        salt_state = "set" if self._config_hash_salt else "empty"
        print(
            f"[config_hash] trial recording under camera_config_hash="
            f"{config_metadata.get('camera_config_hash', '?')} (salt={salt_state})"
        )

        # Set max_frames = self.video_segment_len. self.video_segment_len is either set to max_frames or
        # a value from the config file.
        max_frames = self.video_segment_len

        # Initializing an image queue for each camera
        self.image_queue_dict = {
            c.DeviceSerialNumber: Queue(max_frames) for c in self.cams
        }

        # Initialize intermediate queues for the reading threads
        self.acquisition_queue = {
            c.DeviceSerialNumber: Queue(max_frames) for c in self.cams
        }

        # Initializing a json queue for each camera
        self.json_queue = Queue(max_frames)

        self.records_queue = Queue(max_frames)

        # Set up video writing threads if recording is enabled
        if self.video_base_file is not None:
            # Start a writing thread for each camera
            for c in self.cams:
                serial = c.DeviceSerialNumber
                threading.Thread(
                    name=f"write_image_{serial}",
                    target=write_image_queue,
                    kwargs={
                        "vid_file": self.video_base_file,
                        "image_queue": self.image_queue_dict[serial],
                        "serial": serial,
                        "pixel_format": c.PixelFormat,
                        "acquisition_fps": c.AcquisitionFrameRate,
                        "acquisition_type": self.acquisition_type,
                        "video_segment_len": self.video_segment_len,
                    },
                ).start()

            # Start a writing thread for the json queue
            threading.Thread(
                name="write_metadata",
                target=write_metadata_queue,
                kwargs={
                    "json_file": self.video_base_file,
                    "json_queue": self.json_queue,
                    "records_queue": self.records_queue,
                    "config_metadata": config_metadata,
                },
            ).start()

        def start_cam(i):
            # this won't truly start them until command is send below
            self.cams[i].start()

        with concurrent.futures.ThreadPoolExecutor(
            max_workers=len(self.cams)
        ) as executor:
            l = list(executor.map(start_cam, range(len(self.cams))))

        self.frame_diff = {}
        self.prev_timestamp = {}
        self.timestamp_diff = {}
        self.initial_timestamp = {}
        self.first_bad_frame = {}

        self.cam_serials = []

        print("Acquisition, Resulting, Exposure, DeviceLinkThroughputLimit:")
        for c in self.cams:
            self.acquisition_frame_rate = c.AcquisitionFrameRate
            print(
                f"{c.DeviceSerialNumber}: {self.acquisition_frame_rate}, {c.AcquisitionResultingFrameRate}, {c.ExposureTime}, {c.DeviceLinkThroughputLimit} "
            )
            print(f"Frame Size: {c.Width} {c.Height}")
            print(f"{c.GevSCPSPacketSize}, {c.GevSCPD}")

            if self.gpio_settings["line2"] == "3V3_Enable":
                c.LineSelector = "Line2"
                c.LineMode = "Input"
                c.V3_3Enable = True
            if self.gpio_settings["line3"] == "SerialOn":
                print(c.SerialReceiveQueueCurrentCharacterCount)
                print(c.SerialReceiveQueueMaxCharacterCount)
                c.SerialReceiveQueueClear()
                print(c.SerialReceiveQueueCurrentCharacterCount)

            self.frame_diff[c.DeviceSerialNumber] = 0
            self.prev_timestamp[c.DeviceSerialNumber] = 0
            self.timestamp_diff[c.DeviceSerialNumber] = 0
            self.initial_timestamp[c.DeviceSerialNumber] = 0
            self.first_bad_frame[c.DeviceSerialNumber] = -1

            self.cam_serials.append(c.DeviceSerialNumber)

        self.camera_error_counters: dict[str, dict[str, int]] = {
            serial: {
                "incomplete_frames": 0,
                "exceptions": 0,
                "image_none": 0,
                "bad_frames": 0,
                "total_acquired": 0,
                "frame_id_gaps": 0,
            }
            for serial in self.cam_serials
        }
        config_metadata["camera_error_counters"] = self.camera_error_counters

        # schedule a command to start in 250 ms in the future
        self.cams[0].TimestampLatch()
        value = self.cams[0].TimestampLatchValue
        latchValue = int(value + 0.250 * 1e9)
        self.iface.TLInterface.GevActionTime.SetValue(latchValue)
        self.iface.TLInterface.GevActionGroupKey.SetValue(
            1
        )  # these group/mask/device numbers should match above
        self.iface.TLInterface.GevActionGroupMask.SetValue(1)
        self.iface.TLInterface.GevActionDeviceKey.SetValue(0)
        self.iface.TLInterface.ActionCommand()

        camera_stats_baseline = self._read_camera_stats()

        if self._diagnostics_level >= 1:
            config_metadata["ptp_offset_start"] = self._read_ptp_offsets()
            config_metadata["camera_temperature_start"] = (
                self._read_camera_temperatures()
            )

            from multi_camera.acquisition.diagnostics.system_monitor import (
                SystemMonitor,
                detect_network_interface,
            )

            iface = nic_interface or detect_network_interface()
            if iface:
                self._system_monitor = SystemMonitor(
                    interface=iface, disk_device=disk_device, interval_s=10.0
                )
                self._system_monitor.start()

        # Function to get image from a single camera
        # Set by each camera worker when it exits, for whatever reason, so the
        # metadata loop can tell a dropped camera from a slow one.
        worker_exited = {serial: threading.Event() for serial in self.cam_serials}
        self._camera_dropped_events = []
        stop_requested_at: list[float] = []

        def get_camera_image(camera):
            serial = camera.DeviceSerialNumber
            try:
                _get_camera_image(camera)
            finally:
                if serial in worker_exited:
                    worker_exited[serial].set()

        def end_now(reason: str) -> None:
            """Ask every camera worker to stop at its next frame."""
            print(f"ending acquisition early: {reason}")
            self.stop_recording.set()
            self.stop_frame = self.get_frame_count()
            self.stop_frame_set.set()

        def _get_camera_image(camera):
            camera_serial = camera.DeviceSerialNumber
            pixel_format = camera.PixelFormat
            error_counters = self.camera_error_counters[camera_serial]

            frame_idx = 0
            prev_frame_id = 0
            last_error_print: dict[str, float] = {}
            error_print_interval = 5.0

            def throttled_print(error_type: str, msg: str) -> None:
                now = time.monotonic()
                if now - last_error_print.get(error_type, 0.0) >= error_print_interval:
                    count = error_counters.get(error_type, 0)
                    suffix = f" (x{count} total)" if count > 1 else ""
                    tqdm.write(f"{msg}{suffix}")
                    last_error_print[error_type] = now

            current_filename = self.video_base_file

            while self.acquisition_type == "continuous" or frame_idx < max_frames:
                if self.stop_frame_set.is_set():
                    if frame_idx >= self.stop_frame:
                        print(
                            f"Stopping {camera_serial} recording: {frame_idx},{self.stop_frame}"
                        )
                        self.acquisition_queue[camera_serial].put(None)
                        break

                if (
                    current_filename is not None
                    and frame_idx % self.video_segment_len == 0
                    and frame_idx != 0
                ):
                    current_filename = self.update_filename(current_filename)
                    print(
                        f"{frame_idx} {camera_serial}: Starting new video segment: {current_filename}"
                    )

                try:
                    im_ref = camera.get_image()

                    if im_ref.IsIncomplete():
                        im_stat = im_ref.GetImageStatus()
                        error_counters["incomplete_frames"] += 1
                        throttled_print(
                            "incomplete_frames",
                            f"{camera_serial}: Image incomplete — {PySpin.Image.GetImageStatusDescription(im_stat)}",
                        )
                        im_ref.Release()
                        continue

                    timestamp = im_ref.GetTimeStamp()
                    frame_id = im_ref.GetFrameID()

                    if self.chunk_data:
                        chunk_data = im_ref.GetChunkData()
                        frame_id_abs = chunk_data.GetFrameID()
                        serial_msg, frame_count = self.process_serial_data(camera)

                    if frame_id != prev_frame_id + 1 and prev_frame_id != 0:
                        gap = frame_id - prev_frame_id - 1
                        error_counters["frame_id_gaps"] += abs(gap)

                        self._frame_skip_events.append(
                            {
                                "frame_idx": frame_idx,
                                "camera_serial": camera_serial,
                                "expected_frame_id": prev_frame_id + 1,
                                "actual_frame_id": frame_id,
                                "gap_size": gap,
                                "recovered": self._frame_skip_recovery and gap > 0,
                            }
                        )

                        if self._frame_skip_recovery and gap > 0:
                            if gap > 10:
                                tqdm.write(
                                    f"WARNING: {camera_serial} frame skip gap={gap} "
                                    f"(frame_id {prev_frame_id}→{frame_id}), "
                                    f"inserting {gap} placeholders"
                                )
                            for g in range(gap):
                                missing_fid = prev_frame_id + 1 + g

                                if (
                                    current_filename is None
                                    or camera_serial not in self._frame_shape
                                ):
                                    continue

                                if camera_serial not in self._zero_frames:
                                    self._zero_frames[camera_serial] = np.zeros(
                                        self._frame_shape[camera_serial],
                                        dtype=self._frame_dtype[camera_serial],
                                    )
                                self.image_queue_dict[camera_serial].put(
                                    {
                                        "im": self._zero_frames[camera_serial],
                                        "real_times": 0,
                                        "timestamps": 0,
                                        "base_filename": current_filename,
                                    }
                                )

                                placeholder = {
                                    "image": None,
                                    "timestamp": 0,
                                    "frame_id": missing_fid,
                                    "camera_serial": camera_serial,
                                    "pixel_format": pixel_format,
                                    "base_filename": current_filename,
                                    "skipped": True,
                                }
                                if self.chunk_data:
                                    placeholder["frame_id_abs"] = missing_fid
                                if self.serial_enabled:
                                    placeholder["serial_msg"] = []
                                    placeholder["frame_count"] = -1

                                self.acquisition_queue[camera_serial].put(placeholder)
                                frame_idx += 1
                                error_counters["total_acquired"] += 1

                                if (
                                    frame_idx % self.video_segment_len == 0
                                    and frame_idx != 0
                                ):
                                    current_filename = self.update_filename(
                                        current_filename
                                    )

                                if frame_idx >= max_frames:
                                    break

                    prev_frame_id = frame_id

                except Exception as e:
                    error_counters["exceptions"] += 1
                    err_text = str(e)
                    throttled_print(
                        "exceptions",
                        f"{camera_serial}: Failed to get image — {err_text}",
                    )
                    if "-1002" in err_text or "no longer valid" in err_text:
                        # Disconnect during grab — surface to the operator
                        # and bail out of this worker. Without the break,
                        # the loop would spam -1002 every few ms for the
                        # rest of the trial. Putting None in the
                        # acquisition_queue lets the corresponding writer
                        # thread drain and exit cleanly.
                        self._fire_diagnostic_once(
                            camera_serial=camera_serial,
                            code="camera_disconnected",
                            level="error",
                            message=(
                                f"Camera {camera_serial} disconnected during recording. "
                                "Check the cable and power."
                            ),
                            details={"spinnaker_error": err_text},
                        )
                        self.acquisition_queue[camera_serial].put(None)
                        break
                    elif "-1012" in err_text or "aborted" in err_text:
                        self._fire_diagnostic_once(
                            camera_serial=camera_serial,
                            code="stream_aborted",
                            level="error",
                            message=(
                                f"Camera {camera_serial} stream was aborted. "
                                "The camera may have lost link or been reset."
                            ),
                            details={"spinnaker_error": err_text},
                        )
                        self.acquisition_queue[camera_serial].put(None)
                        break
                    else:
                        classified = classify_spinnaker_error(err_text)
                        if classified is not None:
                            self._fire_diagnostic_once(
                                camera_serial=camera_serial,
                                code=classified["code"],
                                level=classified["level"],
                                message=classified["message"],
                                remediation=classified["remediation"],
                                details={"spinnaker_error": err_text},
                            )
                        else:
                            self._fire_diagnostic_once(
                                camera_serial=camera_serial,
                                code="camera_grab_error",
                                level="warn",
                                message=(
                                    f"Camera {camera_serial} failed to deliver a frame: {err_text}"
                                ),
                                details={"spinnaker_error": err_text},
                            )
                    time.sleep(0.1)
                    continue

                if im_ref is None:
                    error_counters["image_none"] += 1
                    throttled_print("image_none", f"{camera_serial}: Image is None")
                    continue

                try:
                    im = im_ref.GetNDArray()

                    if camera_serial not in self._frame_shape:
                        self._frame_shape[camera_serial] = im.shape
                        self._frame_dtype[camera_serial] = im.dtype

                    if current_filename is not None:
                        self.image_queue_dict[camera_serial].put(
                            {
                                "im": im,
                                "real_times": 0,
                                "timestamps": timestamp,
                                "base_filename": current_filename,
                            }
                        )

                    frame_data = {
                        "image": im,
                        "timestamp": timestamp,
                        "frame_id": frame_id,
                        "camera_serial": camera_serial,
                        "pixel_format": pixel_format,
                        "base_filename": current_filename,
                    }

                    if self.chunk_data:
                        frame_data["frame_id_abs"] = frame_id_abs
                        frame_data["serial_msg"] = serial_msg
                        frame_data["frame_count"] = frame_count

                    # put the frame data into the acquisition queue
                    self.acquisition_queue[camera_serial].put(frame_data)

                except Exception as e:
                    error_counters["bad_frames"] += 1
                    throttled_print("bad_frames", f"{camera_serial}: Bad frame — {e}")
                    continue
                finally:
                    # always be sure to release the image reference
                    if im_ref is not None:
                        im_ref.Release()

                    im_ref = None
                    im = None
                    frame_data = None

                frame_idx += 1
                error_counters["total_acquired"] += 1

        def process_synchronized_metadata():
            frame_idx = 0
            self.frame_counter = 0
            cleanup_frames = 10
            sync_wait_cycles = 0
            last_empty_serials: list[str] = []
            wait_start: float | None = None

            while self.acquisition_type == "continuous" or frame_idx < max_frames:
                if self.stop_recording.is_set():
                    if not self.stop_frame_set.is_set():
                        print("setting stop frame")
                        self.set_stop_frame(cleanup_frames)
                        stop_requested_at.append(time.monotonic())
                    else:
                        print("cleaning_up", frame_idx, self.stop_frame, max_frames)

                        if frame_idx == self.stop_frame:
                            print("exiting metadata loop")
                            break

                empty_queues = [
                    self.acquisition_queue[c].empty() for c in self.cam_serials
                ]
                if any(empty_queues):
                    last_empty_serials = [
                        c for c in self.cam_serials if self.acquisition_queue[c].empty()
                    ]
                    sync_wait_cycles += 1

                    # A camera whose worker exited with an empty queue will
                    # never deliver again (disconnect, aborted stream): end
                    # the take instead of waiting forever (issue #148).
                    gone = [
                        c
                        for c in last_empty_serials
                        if worker_exited[c].is_set() and self.acquisition_queue[c].empty()
                    ]
                    if gone:
                        self._camera_dropped_events.append(
                            {"frame_idx": frame_idx, "cameras": gone, "reason": "worker_exited"}
                        )
                        end_now(f"camera(s) {gone} stopped delivering frames")
                        break
                    if (
                        self.stop_frame_set.is_set()
                        and stop_requested_at
                        and time.monotonic() - stop_requested_at[0] > STOP_DRAIN_TIMEOUT_S
                    ):
                        self._camera_dropped_events.append(
                            {
                                "frame_idx": frame_idx,
                                "cameras": list(last_empty_serials),
                                "reason": "stop_drain_timeout",
                            }
                        )
                        end_now(
                            f"camera(s) {last_empty_serials} did not reach the stop frame "
                            f"within {STOP_DRAIN_TIMEOUT_S:.0f} s"
                        )
                        break

                    if wait_start is None:
                        wait_start = time.monotonic()
                    elif self._diagnostics_level >= 1:
                        elapsed = time.monotonic() - wait_start
                        if elapsed > self._sync_timeout_s:
                            timeout_event: dict = {
                                "frame_idx": frame_idx,
                                "elapsed_s": round(elapsed, 2),
                                "empty_cameras": list(last_empty_serials),
                                "queue_depths": {
                                    c: self.acquisition_queue[c].qsize()
                                    for c in self.cam_serials
                                },
                            }
                            if self._system_monitor is not None:
                                latest = self._system_monitor.get_latest_snapshot()
                                if latest is not None:
                                    timeout_event["system_snapshot"] = latest
                            self._sync_timeout_events.append(timeout_event)
                            wait_start = time.monotonic()

                    time.sleep(0.1)
                    continue

                wait_start = None

                queue_depths = {
                    c: self.acquisition_queue[c].qsize() for c in self.cam_serials
                }

                acquisition_frames = []
                dropped = []
                for c in self.cam_serials:
                    frame_data = self.acquisition_queue[c].get()
                    self.acquisition_queue[c].task_done()
                    if frame_data is None:
                        # The worker's end-of-stream sentinel (disconnect,
                        # aborted stream or stop frame reached).
                        dropped.append(c)
                    acquisition_frames.append(frame_data)
                if dropped:
                    self._camera_dropped_events.append(
                        {"frame_idx": frame_idx, "cameras": dropped, "reason": "sentinel"}
                    )
                    end_now(f"camera(s) {dropped} ended their stream")
                    break

                all_frame_ids = [fd["frame_id"] for fd in acquisition_frames]
                min_fid = min(all_frame_ids)
                frame_id_cross_delta = {
                    fd["camera_serial"]: fd["frame_id"] - min_fid
                    for fd in acquisition_frames
                }

                frame_idx = self.update_progress(frame_idx, max_frames)
                self.increment_frame_counter()

                real_time_images = []
                self.frame_metadata = self.initialize_frame_metadata()

                for frame_data in acquisition_frames:
                    camera_serial = frame_data["camera_serial"]

                    self.frame_metadata["timestamps"].append(frame_data["timestamp"])
                    self.frame_metadata["frame_id"].append(frame_data["frame_id"])
                    self.frame_metadata["camera_serials"].append(camera_serial)
                    self.frame_metadata["exposure_times"].append(15000)
                    self.frame_metadata["frame_rates_binning"].append(30)
                    self.frame_metadata["frame_rates_requested"].append(30)

                    if self.chunk_data:
                        self.frame_metadata["frame_id_abs"].append(
                            frame_data["frame_id_abs"]
                        )
                    if self.serial_enabled:
                        self.frame_metadata["chunk_serial_data"].append(
                            frame_data["frame_count"]
                        )
                        self.frame_metadata["serial_msg"].append(
                            frame_data["serial_msg"]
                        )

                    if self.preview_callback and not frame_data.get("skipped"):
                        real_time_images.append(
                            (
                                frame_data["image"],
                                self.pixel_format_conversion[
                                    frame_data["pixel_format"]
                                ],
                                camera_serial,
                            )
                        )

                    if frame_idx == 0:
                        self.initial_timestamp[camera_serial] = frame_data["timestamp"]

                    prev_ts = self.prev_timestamp[camera_serial]
                    cur_ts = frame_data["timestamp"]
                    if frame_idx > 0 and prev_ts > 0 and cur_ts > 0:
                        interval_ms = (cur_ts - prev_ts) / 1e6
                        expected_ms = 1000.0 / self.acquisition_frame_rate
                        if abs(interval_ms - expected_ms) > expected_ms * 10:
                            jump_ms = interval_ms - expected_ms
                            self._ptp_jump_events.append(
                                {
                                    "camera_serial": camera_serial,
                                    "frame_idx": frame_idx,
                                    "jump_ms": round(jump_ms, 3),
                                    "direction": "forward"
                                    if jump_ms > 0
                                    else "backward",
                                }
                            )
                    self.prev_timestamp[camera_serial] = cur_ts

                self.frame_metadata["sync_wait_cycles"] = sync_wait_cycles
                self.frame_metadata["sync_bottleneck_cameras"] = last_empty_serials
                self.frame_metadata["queue_depths"] = queue_depths
                self.frame_metadata["frame_id_cross_delta"] = frame_id_cross_delta
                sync_wait_cycles = 0
                last_empty_serials = []

                if self._diagnostics_level >= 1:
                    ts_array = [t for t in self.frame_metadata["timestamps"] if t != 0]
                    if len(ts_array) >= 2:
                        spread_ns = max(ts_array) - min(ts_array)
                        spread_ms = spread_ns / 1e6
                        if spread_ms > self._timespread_alert_threshold_ms:
                            alerts = self._timespread_alerts
                            alerts["count"] += 1
                            if alerts["first_frame"] == -1:
                                alerts["first_frame"] = frame_idx
                            alerts["last_frame"] = frame_idx
                            if spread_ms > alerts["max_spread_ms"]:
                                alerts["max_spread_ms"] = round(spread_ms, 3)

                if self.video_base_file is not None:
                    self.frame_metadata["base_filename"] = frame_data["base_filename"]
                    self.json_queue.put(self.frame_metadata)

                if self.preview_callback:
                    self.preview_callback(real_time_images)

                frame_idx += 1

        # Start threads for acquisition
        camera_executor = concurrent.futures.ThreadPoolExecutor(max_workers=len(self.cams))
        metadata_executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        try:
            # Start all camera captures in parallel
            future_to_camera = {
                camera_executor.submit(get_camera_image, camera): camera
                for camera in self.cams
            }

            # Start metadata processing in parallel
            metadata_future = metadata_executor.submit(process_synchronized_metadata)
            self._join_acquisition_threads(metadata_future, future_to_camera, end_now)
        finally:
            camera_executor.shutdown(wait=False)
            metadata_executor.shutdown(wait=False)

        if self.preview_callback:
            self.preview_callback(None)

        self.stop_frame_set.clear()
        self.stop_recording.clear()
        print("Finished recording")

        camera_stats_end = self._read_camera_stats()
        camera_stream_stats: dict[str, dict[str, int]] = {}
        for serial in self.cam_serials:
            delta: dict[str, int] = {}
            for attr in camera_stats_end.get(serial, {}):
                end_val = camera_stats_end[serial][attr]
                start_val = camera_stats_baseline.get(serial, {}).get(attr, 0)
                delta[attr] = end_val - start_val
            camera_stream_stats[serial] = delta
        config_metadata["camera_stream_stats"] = camera_stream_stats

        if self._diagnostics_level >= 1:
            config_metadata["ptp_offset_end"] = self._read_ptp_offsets()
            config_metadata["camera_temperature_end"] = self._read_camera_temperatures()

            if self._system_monitor is not None:
                self._system_monitor.stop()
                config_metadata["system_snapshots"] = (
                    self._system_monitor.get_snapshots()
                )
                self._system_monitor = None

            if self._timespread_alerts["count"] > 0:
                config_metadata["timespread_alerts"] = self._timespread_alerts

            if self._sync_timeout_events:
                config_metadata["sync_timeout_events"] = self._sync_timeout_events

        exposure_times = []
        frame_rates = []
        camera_ids = []
        for c in self.cams:
            # Per camera, so one dropped camera cannot keep the others streaming
            # or the trial from finishing (issue #148).
            try:
                # Recording the final exposure times and requested frame rates for each camera
                # Actual frame rate can be calculated from the timestamps in the output json
                exposure_times.append(c.ExposureTime)
                frame_rates.append(c.BinningHorizontal * 30)

                camera_ids.append(c.DeviceSerialNumber)

                if self.gpio_settings["line2"] == "3V3_Enable":
                    c.LineSelector = "Line2"
                    c.V3_3Enable = False
                    c.LineMode = "Output"
            except Exception as e:  # noqa: BLE001
                print(f"end-of-trial camera readout failed (continuing): {e}")
            try:
                c.stop()
            except Exception as e:  # noqa: BLE001
                print(f"camera stop failed (continuing): {e}")

        records = []
        if self.video_base_file is not None:
            # stop video writing threads and output json file

            # to allow each queue to be processed before moving on
            for c in self.cams:
                self.image_queue_dict[c.DeviceSerialNumber].put(None)
                self.image_queue_dict[c.DeviceSerialNumber].join()

            # to allow the json queue to be processed before moving on
            self.json_queue.put(None)
            self.json_queue.join()

            # go through the records queue and add the records to a list
            for i in range(self.records_queue.qsize()):
                records.append(self.records_queue.get())
                self.records_queue.task_done()

            self.records_queue.join()

        self.set_status("Idle")

        return records

    def validate_sync(
        self,
        n_frames: int = 100,
        timespread_threshold_ms: float = 5.0,
    ) -> dict:
        """Run a short acquisition burst to validate sync quality before a real recording.

        No video or JSON files are written. Returns a dict with validation results.
        Cameras must already be configured via configure_cameras().
        """
        ptp_offsets = self._read_ptp_offsets()
        camera_temperatures = self._read_camera_temperatures()

        self.start_acquisition(
            recording_path=None,
            preview_callback=None,
            max_frames=n_frames,
            diagnostics_level=1,
            timespread_alert_threshold_ms=timespread_threshold_ms,
        )

        alerts = dict(self._timespread_alerts)
        passed = alerts["count"] == 0

        return {
            "passed": passed,
            "n_frames": n_frames,
            "max_timespread_ms": alerts["max_spread_ms"],
            "timespread_alert_count": alerts["count"],
            "ptp_offsets": ptp_offsets,
            "camera_temperatures": camera_temperatures,
        }

    def _join_acquisition_threads(self, metadata_future, future_to_camera, end_now) -> None:
        """Wait for the metadata loop, then for the camera workers, with bounds.

        The metadata loop ends on max_frames, the stop frame, a dropped camera
        or the stop-drain timeout. Workers still blocked afterwards (a stalled
        camera waits in GetNextImage forever) get their stream ended, which
        makes GetNextImage raise, so the trial can finish (issue #148).
        """
        try:
            metadata_future.result()
        except Exception as e:  # noqa: BLE001
            print(f"metadata loop failed: {type(e).__name__}: {e}")
            self._camera_dropped_events.append({"reason": f"metadata_error: {e}"})
            end_now("metadata loop failed")
        done, not_done = concurrent.futures.wait(
            list(future_to_camera), timeout=WORKER_JOIN_TIMEOUT_S
        )
        if not_done:
            stalled = [future_to_camera[f] for f in not_done]
            end_now(f"{len(stalled)} camera worker(s) still running after the metadata loop")
            for camera in stalled:
                try:
                    camera.stop()  # EndAcquisition: unblocks GetNextImage
                except Exception as e:  # noqa: BLE001
                    print(f"stopping a stalled camera raised (continuing): {e}")
            done_late, still_running = concurrent.futures.wait(not_done, timeout=5.0)
            done |= done_late
            if still_running:
                print(f"WARNING: abandoning {len(still_running)} stuck camera worker thread(s)")
        for future in done:
            if future.exception() is not None:
                print(f"camera worker failed: {future.exception()}")

    def stop_acquisition(self):
        self.stop_recording.set()

    def set_excluded_serials(self, serials: set[str]) -> None:
        """Replace the operator-excluded serial list. Cameras whose serials
        appear here are skipped by configure_cameras — neither Init'd nor
        recorded from. Used to work around a single broken camera without
        editing the YAML config. Caller must trigger a reconfigure for the
        change to take effect.
        """
        self.excluded_serials = {str(s) for s in serials}

    def restore_camera_defaults(self, serial: str) -> None:
        """Load the 'Default' UserSet on the named camera and pin it as the
        boot-time UserSet. Equivalent to SpinView's 'Restore Factory Defaults'
        — clears any latched feature state (e.g. DeviceLinkThroughputLimit)
        without a hardware power-cycle.

        Uses explicit PySpin nodemap calls (not simple_pyspin attribute
        syntax) because UserSetLoad is a Command node — simple_pyspin
        doesn't reliably expose Command-node Execute() via attribute access.

        Caller must guarantee no recording is in progress. The camera must be
        present in self.cams (Init'd via configure_cameras).
        """
        target = next(
            (c for c in self.cams if str(c.DeviceSerialNumber) == str(serial)),
            None,
        )
        if target is None:
            raise ValueError(
                f"Camera {serial} not found in self.cams "
                f"(have: {[c.DeviceSerialNumber for c in self.cams]})"
            )

        nodemap = target.cam.GetNodeMap()

        def _read_int(name: str):
            node = PySpin.CIntegerPtr(nodemap.GetNode(name))
            if not PySpin.IsAvailable(node) or not PySpin.IsReadable(node):
                return None
            return node.GetValue()

        before_throughput = _read_int("DeviceLinkThroughputLimit")
        print(
            f"[restore_defaults] camera {serial} "
            f"DeviceLinkThroughputLimit before: {before_throughput}"
        )

        selector = PySpin.CEnumerationPtr(nodemap.GetNode("UserSetSelector"))
        if not PySpin.IsAvailable(selector) or not PySpin.IsWritable(selector):
            raise RuntimeError(
                f"Camera {serial}: UserSetSelector not writable (camera busy?)"
            )
        default_entry = selector.GetEntryByName("Default")
        if default_entry is None or not PySpin.IsAvailable(default_entry):
            raise RuntimeError(
                f"Camera {serial}: 'Default' UserSet not available on this camera"
            )
        selector.SetIntValue(default_entry.GetValue())

        load_cmd = PySpin.CCommandPtr(nodemap.GetNode("UserSetLoad"))
        if not PySpin.IsAvailable(load_cmd) or not PySpin.IsWritable(load_cmd):
            raise RuntimeError(f"Camera {serial}: UserSetLoad command not executable")
        load_cmd.Execute()
        print(f"[restore_defaults] camera {serial} UserSetLoad executed")

        # Pin 'Default' as the boot UserSet so the restore survives a
        # power-cycle (otherwise the camera could reload a different
        # stored UserSet at next boot).
        user_default = PySpin.CEnumerationPtr(nodemap.GetNode("UserSetDefault"))
        if PySpin.IsAvailable(user_default) and PySpin.IsWritable(user_default):
            user_default_entry = user_default.GetEntryByName("Default")
            if user_default_entry is not None and PySpin.IsAvailable(
                user_default_entry
            ):
                user_default.SetIntValue(user_default_entry.GetValue())

        after_throughput = _read_int("DeviceLinkThroughputLimit")
        print(
            f"[restore_defaults] camera {serial} "
            f"DeviceLinkThroughputLimit after: {after_throughput} "
            f"(delta: {None if before_throughput is None or after_throughput is None else after_throughput - before_throughput})"
        )

    def force_camera_ip(
        self,
        mac: str,
        ip: str | None = None,
        mask: str | None = None,
        gateway: str = "0.0.0.0",
        settle_seconds: float = 5.0,
        start_octet: int = 240,
    ) -> dict:
        """Force a camera that's on the wrong subnet to a target IP.

        Re-enumerates ``system.GetInterfaces()`` per ForceIP call so each
        write happens through a fresh ``CameraPtr`` whose Spinnaker
        internal "selected device" state is aligned with the target;
        reusing handles across calls was the targeting bug that an earlier
        revision of this method hit (NULL-pointer derefs and force packets
        landing on the wrong camera).

        If ``ip`` is None the target subnet is auto-detected from
        ``$NETWORK_INTERFACE`` via SIOCGIFNETMASK and the first free IP at
        or above ``start_octet`` is chosen. Otherwise ``ip`` / ``mask`` /
        ``gateway`` are used verbatim — operator override path.

        After the ForceIP packet is sent, waits ``settle_seconds`` and
        re-enumerates to confirm the camera actually moved. Raises
        ``RuntimeError`` if the camera is still off-subnet (firmware
        refused, dormant GVCP, switch ARP staleness — usual fix is
        ``sudo service isc-dhcp-server restart`` then retry).

        Caller must guarantee no recording is in progress, and (per
        operator policy today) we only run this in laptop deployment mode.
        """
        target_mac_int = _mac_str_to_int(mac)

        # Resolve target subnet for the IP we're about to pick (or to verify
        # an operator-supplied IP against). Operator override skips the
        # auto-detect since they're telling us where to put the camera.
        if ip is None:
            interface = os.environ.get("NETWORK_INTERFACE")
            if not interface:
                raise RuntimeError(
                    "Cannot auto-pick an IP: $NETWORK_INTERFACE not set. "
                    "Pass an explicit ip=... or set NETWORK_INTERFACE."
                )
            # Local import to avoid a circular dep at module-load time
            # (health imports nothing from flir_recording_api, but
            # multi_camera.acquisition imports both).
            from multi_camera.acquisition.health import _get_host_interface_network

            subnet = _get_host_interface_network(interface)
            if subnet is None:
                raise RuntimeError(
                    f"Could not detect subnet on {interface}; pass ip=... "
                    f"to override."
                )
            mask_int = _ipv4_to_int(str(subnet.netmask))
            in_use_ips, off_subnet = _enumerate_camera_ips(self.system, subnet)
            target_off = [
                (s, m, cur) for (s, m, cur) in off_subnet if m == target_mac_int
            ]
            if not target_off:
                raise ValueError(
                    f"No off-subnet camera with MAC {mac} on any interface"
                )
            network_base = _ipv4_to_int(str(subnet.network_address))
            new_ip = None
            for octet in range(start_octet, 255):
                candidate = str(ipaddress.IPv4Address(network_base + octet))
                if candidate not in in_use_ips:
                    new_ip = candidate
                    break
            if new_ip is None:
                raise RuntimeError(
                    f"No free IPs in {subnet} at or above .{start_octet}"
                )
            ip = new_ip
        else:
            if mask is None:
                mask = "255.255.255.0"
            subnet = None  # operator override; skip auto-verify against subnet
            mask_int = _ipv4_to_int(mask)

        new_ip_int = _ipv4_to_int(ip)
        gateway_int = _ipv4_to_int(gateway)

        if not _force_one_camera_ip(
            self.system, target_mac_int, new_ip_int, mask_int, gateway_int
        ):
            raise ValueError(
                f"No camera with MAC {mac} found on re-enumeration"
            )

        time.sleep(settle_seconds)

        # Verify the camera actually left the off-subnet list. Skip
        # verification when the operator overrode the subnet — we don't
        # know what "on-subnet" means in that case.
        if subnet is not None:
            _, still_off = _enumerate_camera_ips(self.system, subnet)
            if target_mac_int in {m for _, m, _ in still_off}:
                raise RuntimeError(
                    f"Camera {mac} still off-subnet {settle_seconds}s after "
                    f"ForceIP. The camera is ignoring GVCP (stale switch ARP "
                    f"or dormant state). Try `sudo service isc-dhcp-server "
                    f"restart`, then retry; power-cycle as a last resort."
                )

        return {"mac": mac, "ip": ip}

    async def reset_cameras(self):
        """Reset all the cameras (or those in MCT_CAMERA_ALLOWLIST), reopen the
        system and reconfigure with the previous config.

        A failure leaves the recorder Uninitialized rather than stranded in
        "Resetting" or "Reset complete. Waiting to reconfigure." (issue #148).
        """
        config_file = self.config_file  # grab this before closing as it is cleared

        self.begin_operation()
        try:
            await self._reset_cameras()
        except BaseException as e:
            print(f"reset_cameras failed ({type(e).__name__}: {e}); rolling back")
            try:
                self._get_pyspin_system()
            except Exception as e2:  # noqa: BLE001
                print(f"reopening the PySpin system after a failed reset raised: {e2}")
            self.cams = []
            self.set_status("Uninitialized")
            raise
        finally:
            self.end_operation()

        if config_file is not None and config_file != "":
            await self.configure_cameras(config_file)

    async def _reset_cameras(self):
        self.set_status("Resetting")
        await asyncio.sleep(0.1)  # let the web service update with this message

        self.close()
        allowlist = camera_allowlist()

        print("Reopening and resetting")
        # Local Get/Release pair, separate from the simple_pyspin singleton.
        system = PySpin.System.GetInstance()
        cams = system.GetCameras()

        try:
            n_cams = cams.GetSize()
            print(f"Resetting {n_cams} cameras.")

            def reset_cam_by_index(i: int) -> tuple[str, str | None]:
                try:
                    c = cams[i]
                    serial = c.TLDevice.DeviceSerialNumber.GetValue()
                except Exception as e:
                    return f"index={i}", f"could not read serial: {e}"
                if allowlist is not None and serial not in allowlist:
                    print(f"Not resetting camera {serial}: not in MCT_CAMERA_ALLOWLIST")
                    return serial, None
                try:
                    print(f"Opening and resetting camera {serial}")
                    c.Init()
                    c.DeviceReset()
                    c.DeInit()
                    del c
                    return serial, None
                except Exception as e:
                    return serial, str(e)

            if n_cams > 0:
                with concurrent.futures.ThreadPoolExecutor(
                    max_workers=n_cams
                ) as executor:
                    results = list(
                        executor.map(reset_cam_by_index, range(n_cams))
                    )
            else:
                results = []

            failures = [(s, err) for s, err in results if err is not None]
            for serial, err in failures:
                print(f"  ! Failed to reset {serial}: {err}")
            if failures:
                print(
                    f"WARNING: {len(failures)} of {n_cams} cameras failed to "
                    "reset. Power-cycle those cameras manually if they remain "
                    "unresponsive."
                )
        finally:
            cams.Clear()
            system.ReleaseInstance()

        self.set_status("Reset complete. Waiting to reconfigure.")
        await asyncio.sleep(15)

        # set up the PySpin system reference again
        self._get_pyspin_system()

    def close(self):
        """Close all the cameras and release the system"""

        self._unregister_interface_events()

        if len(self.cams) > 0:

            def close_cam(c):
                # Every read off c can raise CameraError if the camera was
                # unplugged. Guard each step independently so one dead
                # handle doesn't prevent the rest of the cameras (and the
                # system release) from being cleaned up.
                serial = "?"
                try:
                    serial = c.DeviceSerialNumber
                except Exception:  # noqa: BLE001
                    pass
                print("Closing camera", serial)
                try:
                    c.cam.DeInit()
                except Exception as e:  # noqa: BLE001
                    print(f"DeInit on {serial} raised (continuing): {e}")
                try:
                    c.close()
                except Exception as e:  # noqa: BLE001
                    print(f"close on {serial} raised (continuing): {e}")
                del c

            # Use list() to force materialization of all futures, so any
            # exception that DID slip past the inner guards is collected
            # rather than swallowed by the executor's iterator.
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=len(self.cams)
            ) as executor:
                list(executor.map(close_cam, self.cams))

        self.cams = []

        if self.iface is not None:
            del self.iface
            self.iface = None

        simple_pyspin._SYSTEM.ReleaseInstance()
        del simple_pyspin._SYSTEM
        simple_pyspin._SYSTEM = None

        self.system = None

        self.config_file = None

        print("PySpin system released")

    def reset(self):
        self.close()
        self._get_pyspin_system()


if __name__ == "__main__":
    import argparse
    import signal

    parser = argparse.ArgumentParser(description="Record video from GigE FLIR cameras")
    parser.add_argument("vid_file", help="Video file to write")
    parser.add_argument(
        "-m", "--max_frames", type=int, default=1000, help="Maximum frames to record"
    )
    parser.add_argument(
        "-n", "--num_cams", type=int, default=4, help="Number of input cameras"
    )
    parser.add_argument(
        "-r", "--reset", default=False, action="store_true", help="Reset cameras first"
    )
    parser.add_argument(
        "-p",
        "--preview",
        default=False,
        action="store_true",
        help="Allow real-time visualization of video",
    )
    parser.add_argument(
        "-s",
        "--scaling",
        type=float,
        default=0.5,
        help="Ratio to use for scaling the real-time visualization output (should be a float between 0 and 1)",
    )
    parser.add_argument(
        "-c", "--config", default="", type=str, help="Path to a config.yaml file"
    )
    args = parser.parse_args()

    print(args.config)
    acquisition = FlirRecorder()
    asyncio.run(
        acquisition.configure_cameras(config_file=args.config, num_cams=args.num_cams)
    )

    print(asyncio.run(acquisition.get_camera_status()))

    if args.reset:
        print("reset")
        asyncio.run(acquisition.reset_cameras())

    # time.sleep(5)

    # Get the timestamp that should be used for the file names
    now = datetime.datetime.now()
    time_str = now.strftime("%Y%m%d_%H%M%S")
    filename = f"{args.vid_file}_{time_str}.mp4"

    # install a signal handler to call stop acquisition on Ctrl-C
    signal.signal(signal.SIGINT, lambda sig, frame: acquisition.stop_acquisition())

    # loop = asyncio.get_event_loop()
    # loop.run_until_complete(acquisition.start_acquisition(recording_path=filename, max_frames=args.max_frames))
    acquisition.start_acquisition(recording_path=filename, max_frames=args.max_frames)

    acquisition.close()
