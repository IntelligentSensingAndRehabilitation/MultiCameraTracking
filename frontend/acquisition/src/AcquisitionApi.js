import React from 'react';
import { useState, useEffect, useRef, createContext } from 'react';
import axios from 'axios';

// API host resolution. Prefer an explicitly-configured, non-localhost host; but
// otherwise use the host the page is being served from, so the GUI works from any
// machine without a build-time base URL (the same way the FastAPI-served page does
// with relative calls). A bare 'localhost' — the default .env value — is treated as
// unset, so a browser on another machine still reaches the server instead of itself.
const _configuredHost = process.env.REACT_APP_BASE_URL;

// REACT_APP_BASE_URL must be a bare hostname or IP. A value such as
// 'http://localhost:3000/' produces API URLs like 'http://http://localhost:3000/:8000',
// so every backend call fails and the GUI looks empty. The backend cannot report
// this (the GUI cannot reach it), so it is detected here and shown as a banner.
export const BASE_URL_ERROR =
    _configuredHost && /[:/]/.test(_configuredHost)
        ? `REACT_APP_BASE_URL in .env is "${_configuredHost}", but it must be a bare ` +
          `hostname or IP with no "http://", port, or slash (for example "localhost", ` +
          `"jc-compute02.ric.org", or "192.168.1.50"). The GUI cannot reach the acquisition server until this is ` +
          `fixed. Edit .env and restart the acquisition system.`
        : null;

const BASE_HOSTNAME =
    _configuredHost && _configuredHost !== 'localhost'
        ? _configuredHost
        : (typeof window !== 'undefined' && window.location.hostname) || 'localhost';

const BASE_URL = `${BASE_HOSTNAME}:8000/api/v1`;
const API_BASE_URL = `http://${BASE_URL}`;
const WS_BASE_URL = `ws://${BASE_URL}/ws`;
const WS_DIAGNOSTICS_URL = `ws://${BASE_URL}/ws/diagnostics`;
const MAX_SESSION_INSIGHTS = 50;

const initialState = {
    partipant: "",
    recordingDir: "",
    recordingFilename: "",
    availableConfigs: [],
}

export const AcquisitionState = createContext(initialState);

// Mirrors backend `_BUSY_PYSPIN_STATES` in multi_camera/backend/fastapi.py.
// Any recovery / reconfigure action the operator can trigger from the GUI
// (Force IP, Exclude/Include, Restore defaults, Restart acquisition) is
// refused by the backend in any of these states, so the corresponding
// frontend buttons should disable to match — otherwise the operator clicks
// and gets a 409 toast instead of an obviously-unavailable button.
const BUSY_PYSPIN_STATES = [
    'Configuring',
    'Synchronizing',
    'Synchronized',
    'Starting',
    'Recording',
    'Resetting',
    'Reset complete. Waiting to reconfigure.',
];

export const isBusyPySpinState = (status) =>
    BUSY_PYSPIN_STATES.includes(status);

export const useEffectOnce = (effect) => {

    const destroyFunc = useRef();
    const effectCalled = useRef(false);
    const renderAfterCalled = useRef(false);
    const [, setVal] = useState(0);

    if (effectCalled.current) {
        renderAfterCalled.current = true;
    }

    useEffect(() => {

        // only execute the effect first time around
        if (!effectCalled.current) {
            destroyFunc.current = effect();
            effectCalled.current = true;
        }

        // this forces one render after the effect is run
        setVal(val => val + 1);

        return () => {
            // if the comp didn't render since the useEffect was called,
            // we know it's the dummy React cycle
            if (!renderAfterCalled.current) { return; }
            if (destroyFunc.current) {
                console.log(destroyFunc.current);
                destroyFunc.current();
            }
        };
    }, []);
};

export const AcquisitionApi = (props) => {

    const [participant, setParticipant] = useState("");
    const [cameraStatusList, setCameraStatusList] = useState([]);
    const [availableConfigs, setAvailableConfigs] = useState([]);
    const [currentConfig, setCurrentConfig] = useState('');
    const [priorRecordings, setPriorRecordings] = useState([]);
    const [recordingSystemStatus, setRecordingSystemStatus] = useState(null);
    const [recordingDir, setRecordingDir] = useState('');
    const [recordingFileBase, setRecordingFileBase] = useState('');
    const [recordingFilename, setRecordingFilename] = useState('');
    const [recordingProgress, setRecordingProgress] = useState('');
    const [keypoints] = useState([]);
    const [diskSpaceInfo, setDiskSpaceInfo] = useState(null);
    const [showDiskWarningModal, setShowDiskWarningModal] = useState(false);
    const [diskWarningOnStartup, setDiskWarningOnStartup] = useState(false);
    const [isPreview, setIsPreview] = useState(false);
    const [selectedCamera, setSelectedCamera] = useState(null);
    const [healthReport, setHealthReport] = useState(null);
    const [sessionInsights, setSessionInsights] = useState([]);
    const [sessionSummary, setSessionSummary] = useState(null);

    useEffect(() => {
        // axios.interceptors.request.use(request => {
        //     console.log('Starting Request', JSON.stringify(request, null, 2))
        //     return request
        // })
        // axios.interceptors.response.use(response => {
        //     console.log('Response:', JSON.stringify(response, null, 2))
        //     return response
        // })
    }, []);

    useEffectOnce(() => {
        // Persist a single socket ref across reconnect attempts and a flag
        // so the cleanup function knows we're intentionally closing.
        const url = `${WS_BASE_URL}`;
        const state = { socket: null, closed: false, backoffMs: 500 };

        const connect = () => {
            console.log("Connecting to websocket..." + url);
            const socket = new WebSocket(url);
            state.socket = socket;

            socket.onopen = () => {
                console.log("WebSocket connection established " + url);
                state.backoffMs = 500;
                // Re-fetch the authoritative status on every (re)open so
                // the GUI never sits with stale recordingSystemStatus if
                // a broadcast was missed while disconnected.
                fetchRecordingStatus();
            };

            socket.onmessage = (event) => {
                const data = JSON.parse(event.data);
                if (data.status !== undefined) {
                    setRecordingSystemStatus(data.status);
                }
                if (data.progress !== undefined) {
                    setRecordingProgress(Math.ceil(data.progress * 100));
                }
            };

            socket.onclose = (event) => {
                console.log("WebSocket connection closed " + url, event);
                if (state.closed) return;
                // Backoff: 0.5s → 1s → 2s → 4s → cap at 5s
                const delay = state.backoffMs;
                state.backoffMs = Math.min(state.backoffMs * 2, 5000);
                setTimeout(connect, delay);
            };

            socket.onerror = (event) => {
                console.log("WebSocket error observed " + url + ":", event);
            };
        };

        connect();

        return () => {
            state.closed = true;
            console.log("Closing WebSocket " + url + " ...");
            if (state.socket) state.socket.close();
        };
    }, []);

    useEffectOnce(() => {
        const state = { socket: null, closed: false, backoffMs: 500 };

        const appendInsight = (env, dedupKey) => {
            setSessionInsights(prev => {
                if (prev.some(i => dedupKey(i) === dedupKey(env))) return prev;
                const next = [...prev, env];
                return next.length > MAX_SESSION_INSIGHTS
                    ? next.slice(-MAX_SESSION_INSIGHTS)
                    : next;
            });
        };

        const connect = () => {
            const socket = new WebSocket(WS_DIAGNOSTICS_URL);
            state.socket = socket;
            console.log("Connecting to diagnostics websocket...", WS_DIAGNOSTICS_URL);

            socket.onopen = () => {
                console.log("Diagnostics WebSocket connection established");
                state.backoffMs = 500;
                // Re-fetch health on every (re)open so a dropped health_report
                // broadcast doesn't leave the GUI stuck on a stale banner.
                fetchHealth();
            };

            socket.onmessage = (event) => {
                const env = JSON.parse(event.data);
                switch (env.type) {
                    case "health_report":
                        fetchHealth();
                        break;
                    case "session_insight":
                        appendInsight(env, (i) => i.message);
                        break;
                    case "error":
                        fetchHealth();
                        appendInsight(env, (i) => `${i.code}::${i.message}`);
                        break;
                    default:
                        break;
                }
            };

            socket.onclose = () => {
                console.log("Diagnostics WebSocket closed");
                if (state.closed) return;
                const delay = state.backoffMs;
                state.backoffMs = Math.min(state.backoffMs * 2, 5000);
                setTimeout(connect, delay);
            };

            socket.onerror = (event) => {
                console.log("Diagnostics WebSocket error:", event);
            };
        };

        connect();

        return () => {
            state.closed = true;
            if (state.socket) state.socket.close();
        };
    }, []);

    useEffect(() => {
        fetchCameraStatus();
        fetchConfigs();
        fetchRecordings();
        fetchCurrentConfig();
        fetchRecordingStatus();
        fetchSession();
        fetchDiskStatus();
        fetchHealth();
    }, []);

    useEffect(() => {
        console.log("recordingDir: " + recordingDir);
        console.log("recordingFileBase: " + recordingFileBase);
        console.log("recordingFilename: " + recordingFilename);
    }, [recordingDir, recordingFileBase, recordingFilename]);

    async function fetchSession() {
        try {
            const response = await axios.get(`${API_BASE_URL}/session`);
            const data = response.data;

            setParticipant(data.participant_name);
            setRecordingDir(data.recording_path);
            setRecordingFileBase(data.participant_name);
        } catch (error) {
            // No session exists yet, which is fine - just ignore the error
            console.log("No active session");
        }
    }

    const fetchHealth = async (forceRefresh = false) => {
        try {
            const path = forceRefresh ? "/health/refresh" : "/health";
            const method = forceRefresh ? "post" : "get";
            const response = await axios({ method, url: `${API_BASE_URL}${path}` });
            setHealthReport(response.data);
        } catch (error) {
            console.error("Error fetching health:", error);
        }
    };

    const fetchSessionSummary = async () => {
        try {
            const response = await axios.get(`${API_BASE_URL}/health/session_summary`);
            setSessionSummary(response.data);
        } catch (error) {
            // 404 = no active session; anything else = transient backend issue
            // (e.g. session dir not yet populated). Both surface as "no
            // summary available" to the operator.
            setSessionSummary(null);
        }
    };

    async function fetchDiskStatus() {
        try {
            const response = await axios.get(`${API_BASE_URL}/status`);
            const data = response.data;
            console.log("Disk status: ", data);
            setDiskSpaceInfo(data);

            // Show warning modal on startup if disk space is low
            if (data.disk_space_warning) {
                setDiskWarningOnStartup(true);
                setShowDiskWarningModal(true);
            }
        } catch (error) {
            console.error("Error fetching disk status:", error);
        }
    }

    async function newSession(participant) {
        if (participant && participant.length > 0) {
            console.log("Creating new session for participant: ", participant);
            const response = await axios.post(`${API_BASE_URL}/session`, null,
                {
                    headers: {
                        'Content-Type': 'application/json',
                    }, params:
                    {
                        subject_id: participant,
                    }
                });

            const data = response.data;
            console.log(data);

            setParticipant(data.participant_name);
            setRecordingDir(data.recording_path);
            setRecordingFileBase(data.participant_name);
        }
    }

    async function newTrial(comment, max_frames) {

        // set max frames to 100 if undefined
        if (max_frames === undefined) {
            max_frames = 100;
        }

        setIsPreview(false);
        setSelectedCamera(null);

        if (participant && participant.length > 0) {
            console.log("Starting recording for participant: ", participant);
            const response = await axios.post(`${API_BASE_URL}/new_trial`,
                {
                    recording_dir: recordingDir,
                    recording_filename: recordingFileBase,
                    comment: comment,
                    max_frames: max_frames
                });

            const data = response.data;
            console.log(data);

            // Update disk space info from response
            setDiskSpaceInfo({
                disk_space_gb_remaining: data.disk_space_gb_remaining,
                disk_space_percent_remaining: data.disk_space_percent_remaining,
                disk_space_warning: data.disk_space_warning,
                disk_space_total_gb: data.disk_space_total_gb
            });

            // Show warning if disk space is low
            if (data.disk_space_warning) {
                setDiskWarningOnStartup(false);
                setShowDiskWarningModal(true);
            }

            setRecordingProgress(0);
            setRecordingFilename(data.recording_file_name);
        }
    }

    async function calibrationVideo(max_frames) {
        if (participant && participant.length > 0) {
            console.log("Creating new session for participant: ", participant);
            const response = await axios.post(`${API_BASE_URL}/new_trial`,
                {
                    recording_dir: recordingDir,
                    recording_filename: "calibration",
                    comment: "charuco",
                    max_frames: max_frames
                });

            const data = response.data;
            console.log(data);
            setRecordingProgress(0);
            setRecordingFilename(data.recording_file_name);
        }
    }

    async function previewVideo(max_frames) {
        if (!participant || participant.length === 0) return;
        setIsPreview(true);
        setSelectedCamera(null);
        await axios.post(`${API_BASE_URL}/preview`,
            {
                max_frames: max_frames
            });
        setRecordingProgress(0);
    }

    async function stopAcquisition() {
        setIsPreview(false);
        setSelectedCamera(null);
        await axios.post(`${API_BASE_URL}/stop`);
    }

    const fetchCameraStatus = async () => {
        const response = await axios.get(`${API_BASE_URL}/camera_status`);
        setCameraStatusList(response.data);
    };

    const fetchRecordingStatus = async () => {
        const response = await axios.get(`${API_BASE_URL}/recording_status`);
        console.log("fetchRecordingStatus: ", response.data);
        setRecordingSystemStatus(response.data);
    };

    const fetchRecordings = async () => {
        const response = await axios.get(`${API_BASE_URL}/prior_recordings`);
        setPriorRecordings(response.data);
    };

    async function fetchRecordingDb() {
        const response = await axios.get(`${API_BASE_URL}/recording_db`);
        console.log("Recording DB: ", response.data)
        return response.data;
    };

    // SMPL functions

    async function fetchSmplTrials(selectedModel) {
        // Get a list of all SMPL trials
        console.log("Fetching SMPL trials");
        const recordings = await axios.get(`${API_BASE_URL}/smpl_trials`, {
            params: {
                model: selectedModel
            }
        });
        console.log(recordings.data);
        return recordings.data;
    }

    async function fetchSmpl(filename, selectedModel) {
        // Fetch the biomechanics data for the given recording
        console.log("Fetching SMPL for: " + filename)
        const response = await axios.get(`${API_BASE_URL}/smpl`, {
            params: {
                filename: filename,
                model: selectedModel
            }
        });

        const data = response.data;
        // unpack the base64 encoded mesh data
        data.meshes = JSON.parse(Buffer.from(data.meshes, 'base64'))

        console.log("Received SMPL: ", data)
        return data;
    }

    // Camera configuration settings

    const fetchConfigs = async () => {
        const response = await axios.get(`${API_BASE_URL}/configs`);
        setAvailableConfigs(response.data);
    };

    const fetchCurrentConfig = async () => {
        const response = await axios.get(`${API_BASE_URL}/current_config`);
        console.log("fetchCurrentConfig: ", response.data);
        setCurrentConfig(response.data);
    };

    const updateConfig = async (newConfig) => {
        console.log("Updating config: ", newConfig);
        await axios.post(`${API_BASE_URL}/current_config`, { config: newConfig });
        await fetchCurrentConfig();
        await fetchCameraStatus();
    };

    const resetCameras = async () => {
        console.log("resetCameras");
        await axios.post(`${API_BASE_URL}/reset_cameras`);
        fetchCameraStatus();
    };

    const restartAcquisition = async () => {
        const response = await axios.post(`${API_BASE_URL}/restart_acquisition`);
        await fetchCameraStatus();
        await fetchHealth(true);
        return response.data;
    };

    const restoreCameraDefaults = async (serial) => {
        const response = await axios.post(`${API_BASE_URL}/cameras/${serial}/restore_defaults`);
        await fetchCameraStatus();
        await fetchHealth(true);
        return response.data;
    };

    const setCameraExcluded = async (serial, excluded) => {
        const path = excluded ? 'exclude' : 'include';
        const response = await axios.post(`${API_BASE_URL}/cameras/${serial}/${path}`);
        await fetchCameraStatus();
        await fetchHealth(true);
        return response.data;
    };

    const markRigRecalibrate = async () => {
        const response = await axios.post(`${API_BASE_URL}/rig/recalibrate`);
        return response.data;
    };

    const forceIpCamera = async (mac, ip, mask, gateway) => {
        const body = {};
        if (ip) body.ip = ip;
        if (mask) body.mask = mask;
        if (gateway) body.gateway = gateway;
        const response = await axios.post(
            `${API_BASE_URL}/cameras/${encodeURIComponent(mac)}/force_ip`,
            body
        );
        await fetchHealth(true);
        return response.data;
    };

    /* Code for editing recording database */

    const getMatchingPriorRecordings = async (participant, filename) => {
        const matched = priorRecordings.filter((recording) => {
            return recording.participant === participant && recording.filename === filename;
        });
        // Check there is only one matching recording and return that
        if (matched.length === 1) {
            return matched[0];
        }
        else {
            // When querying the non-active session, then need to get the whole DB
            // to search through

            const recordingDb = await fetchRecordingDb();

            // get the list of sessions that match this participant
            const participant_sessions = recordingDb.filter((session) => {
                console.log("session.participant: ", session);
                return session.name === participant;
            })[0].sessions;

            // find the recording within the list of sessions that matches the filename
            for (let session of participant_sessions) {

                const matchedRecording = session.recordings.filter((recording) => {
                    return recording.filename === filename;
                });
                if (matchedRecording.length === 1) {
                    const prior_recording = {
                        participant: participant,
                        filename: filename,
                        recording_timestamp: matchedRecording[0].recording_timestamp,
                        // Whole metadata container — must round-trip unknown keys on update
                        metadata: matchedRecording[0].metadata,
                        config_file: matchedRecording[0].config_file,
                        should_process: matchedRecording[0].should_process,
                        timestamp_spread: matchedRecording[0].timestamp_spread,
                        duration: matchedRecording[0].duration
                    }
                    console.log("prior_recording: ", prior_recording)
                    return prior_recording;
                }
            }
            return null;
        }
    }

    const toggleProcess = async (participant, filename, isChecked) => {
        console.log(`Should process changed for ${participant} ${filename}: ${isChecked}`);
        const matchedRecording = await getMatchingPriorRecordings(participant, filename);
        matchedRecording.should_process = isChecked;
        await axios.post(`${API_BASE_URL}/update_recording`, matchedRecording);
        fetchRecordings();
    }

    const changeComment = async (participant, filename, newComment) => {
        console.log(`Comment changed for ${participant} ${filename}: ${newComment}`);
        const matchedRecording = await getMatchingPriorRecordings(participant, filename);
        // Mutate only the comment element; Object.assign preserves other container keys (e.g. 10mwt_time)
        matchedRecording.metadata = Object.assign({}, matchedRecording.metadata || {}, { comment: newComment });
        await axios.post(`${API_BASE_URL}/update_recording`, matchedRecording);
        fetchRecordings();
    };

    const runCalibration = async (participant, filename, isCharuco) => {
        console.log(`Calibration running for ${participant} ${filename}`);
        const matchedRecording = await getMatchingPriorRecordings(participant, filename);
        const response = await axios.post(`${API_BASE_URL}/calibrate`, matchedRecording, {
            params: {
                charuco_flag: isCharuco
            }
        });
        return response.data;
    };

    const fetchCalibrationStatus = async (filename) => {
        const response = await axios.get(`${API_BASE_URL}/calibration_status`, {
            params: { filename: filename }
        });
        return response.data;
    };

    async function selectCamera(cameraIndex) {
        await axios.post(`${API_BASE_URL}/select_camera`, { camera_index: cameraIndex });
        setSelectedCamera(cameraIndex);
    }

    const processSession = async (participant, session, video_project) => {
        console.log(`Processing session ${session} for ${participant}`);
        await axios.post(`${API_BASE_URL}/process_session`, {
            participant_name: participant,
            session_date: session,
            video_project: video_project
        });
    }

    useEffect(() => {
        //Implementing the setInterval method
        //const interval = setInterval(() => {
        fetchCameraStatus()
        fetchRecordings()
        //}, 500);

        //Clearing the interval
        //return () => clearInterval(interval);
    }, [recordingSystemStatus, participant]);

    return (<AcquisitionState.Provider value={{
        participant: participant,
        recordingDir: recordingDir,
        recordingFileBase: recordingFileBase,
        recordingFilename: recordingFilename,
        availableConfigs: availableConfigs,
        currentConfig: currentConfig,
        cameraStatusList: cameraStatusList,
        priorRecordings: priorRecordings,
        videoUrl: `ws://${BASE_URL}/video_ws`,
        meshUrl: `ws://${BASE_URL}/mesh_ws`,
        recordingSystemStatus: recordingSystemStatus,
        recordingProgress: recordingProgress,
        keypoints: keypoints,
        diskSpaceInfo: diskSpaceInfo,
        showDiskWarningModal: showDiskWarningModal,
        setShowDiskWarningModal: setShowDiskWarningModal,
        diskWarningOnStartup: diskWarningOnStartup,
        isPreview: isPreview,
        selectedCamera: selectedCamera,
        selectCamera,
        resetCameras,
        restartAcquisition,
        restoreCameraDefaults,
        setCameraExcluded,
        forceIpCamera,
        markRigRecalibrate,
        newSession,
        newTrial,
        previewVideo,
        calibrationVideo,
        updateConfig,
        stopAcquisition,
        setRecordingFileBase,
        fetchRecordingDb,
        toggleProcess,
        changeComment,
        runCalibration,
        fetchCalibrationStatus,
        processSession,
        fetchSmplTrials,
        fetchSmpl,
        healthReport: healthReport,
        sessionInsights: sessionInsights,
        sessionSummary: sessionSummary,
        fetchHealth,
        fetchSessionSummary,
    }}> {props.children} </AcquisitionState.Provider >)
    //return (<div> {children} </div>)
};
