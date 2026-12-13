import React from 'react';
import { useState, useContext, useRef, useCallback } from "react";
import { Row, Image } from "react-bootstrap";
import Accordion from 'react-bootstrap/Accordion';
import { AcquisitionState, useEffectOnce } from "../AcquisitionApi";
import { H264PreviewDecoder, parseCv01Packet, webCodecsAvailable } from "../h264Preview";


const Video = () => {
    const { videoUrl, isPreview, selectedCamera, selectCamera, cameraStatusList } = useContext(AcquisitionState);
    const [imageSrc, setImageSrc] = useState("");
    const [showCanvas, setShowCanvas] = useState(false);
    const canvas = useRef(null);
    const decoder = useRef(null);
    const ws = useRef(null);
    const lastUrl = useRef("");
    const pendingUrl = useRef("");
    const rafId = useRef(0);

    useEffectOnce(() => {

        const drawFrame = (frame) => {
            const target = canvas.current;
            if (target !== null) {
                if (target.width !== frame.displayWidth || target.height !== frame.displayHeight) {
                    target.width = frame.displayWidth;
                    target.height = frame.displayHeight;
                }
                target.getContext("2d").drawImage(frame, 0, 0);
                setShowCanvas(true);
            }
            frame.close();
        };

        // Coalesce 30+ Hz frames to one React render per refresh; without
        // this the per-frame fiber-tree walk drowns the page in allocations.
        const showJpeg = (data) => {
            const blob = new Blob([data], { type: "image/jpeg" });
            const url = URL.createObjectURL(blob);
            if (pendingUrl.current) {
                URL.revokeObjectURL(pendingUrl.current);
            }
            pendingUrl.current = url;
            if (rafId.current === 0) {
                rafId.current = requestAnimationFrame(() => {
                    rafId.current = 0;
                    const next = pendingUrl.current;
                    pendingUrl.current = "";
                    if (lastUrl.current) {
                        URL.revokeObjectURL(lastUrl.current);
                    }
                    lastUrl.current = next;
                    setImageSrc(next);
                    setShowCanvas(false);
                });
            }
        };

        const connect = (useH264) => {
            console.log('Connecting to video websocket...');

            const socket = new WebSocket(useH264 ? `${videoUrl}?codec=auto` : videoUrl);
            socket.binaryType = "arraybuffer";
            ws.current = socket;

            if (useH264) {
                decoder.current = new H264PreviewDecoder(drawFrame, (error) => {
                    console.log("H.264 preview failed, falling back to JPEG:", error);
                    decoder.current = null;
                    socket.onmessage = null;
                    socket.close();
                    connect(false);
                });
            }

            socket.onopen = () => {
                console.log("Video WebSocket connected");
            };

            // The server sends JPEG when it has no H.264 encoder, or predates ?codec=.
            socket.onmessage = (event) => {
                const packet = parseCv01Packet(event.data);
                if (packet === null) {
                    showJpeg(event.data);
                } else if (decoder.current !== null) {
                    decoder.current.decode(packet);
                }
            };

            socket.onclose = () => {
                console.log("Video WebSocket disconnected");
            };

            socket.onerror = (event) => {
                console.log("Video WebSocket error observed:", event);
            };
        };

        connect(webCodecsAvailable());

        return () => {
            if (rafId.current !== 0) {
                cancelAnimationFrame(rafId.current);
                rafId.current = 0;
            }
            if (pendingUrl.current) {
                URL.revokeObjectURL(pendingUrl.current);
                pendingUrl.current = "";
            }
            if (decoder.current !== null) {
                decoder.current.close();
                decoder.current = null;
            }
            if (ws.current) {
                ws.current.close();
            }
            if (lastUrl.current) {
                URL.revokeObjectURL(lastUrl.current);
                lastUrl.current = "";
            }
        };
    }, []);

    const handleImageClick = useCallback((e) => {
        if (!isPreview || selectedCamera !== null) return;
        const rect = e.target.getBoundingClientRect();
        const relX = (e.clientX - rect.left) / rect.width;
        const relY = (e.clientY - rect.top) / rect.height;
        const numCameras = cameraStatusList.length;
        if (numCameras === 0) return;
        const gridWidth = Math.ceil(Math.sqrt(numCameras));
        const gridHeight = Math.ceil(numCameras / gridWidth);
        const col = Math.floor(relX * gridWidth);
        const row = Math.floor(relY * gridHeight);
        const index = row * gridWidth + col;
        if (index < numCameras) {
            selectCamera(index);
        }
    }, [isPreview, selectedCamera, cameraStatusList, selectCamera]);

    const handleClose = useCallback(() => {
        selectCamera(null);
    }, [selectCamera]);

    const showClickable = isPreview && selectedCamera === null;

    return (
        <Accordion defaultActiveKey="0" className="g-4 p-2">
            <Accordion.Item eventKey="0">
                < Accordion.Header > Video Preview</Accordion.Header >
                <Accordion.Body>

                    <Row md={10} className="g-4 p-2">
                        <div style={{ position: 'relative', display: 'inline-block' }}>
                            <Image
                                id="video_stream"
                                src={imageSrc}
                                rounded
                                onClick={handleImageClick}
                                style={{ cursor: showClickable ? 'pointer' : 'default', width: '100%', display: showCanvas ? 'none' : undefined }}
                            />
                            <canvas
                                ref={canvas}
                                className="rounded"
                                onClick={handleImageClick}
                                style={{ cursor: showClickable ? 'pointer' : 'default', width: '100%', display: showCanvas ? undefined : 'none' }}
                            />
                            {isPreview && selectedCamera !== null && (
                                <button
                                    onClick={handleClose}
                                    style={{
                                        position: 'absolute',
                                        top: '10px',
                                        right: '25px',
                                        background: 'rgba(0, 0, 0, 0.6)',
                                        color: 'white',
                                        border: 'none',
                                        borderRadius: '50%',
                                        width: '36px',
                                        height: '36px',
                                        fontSize: '18px',
                                        cursor: 'pointer',
                                        display: 'flex',
                                        alignItems: 'center',
                                        justifyContent: 'center',
                                        lineHeight: '1',
                                    }}
                                    aria-label="Close zoom"
                                >
                                    ✕
                                </button>
                            )}
                        </div>
                    </Row>
                </Accordion.Body>
            </Accordion.Item >
        </Accordion >
    );
};

export default Video;
