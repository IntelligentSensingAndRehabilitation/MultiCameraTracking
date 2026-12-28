const fs = require("fs");
const os = require("os");
const path = require("path");
const { defineConfig, devices } = require("@playwright/test");

// The GUI talks to port 8000 of the host it was loaded from. A loopback address of its own keeps
// the tests away from a backend on 127.0.0.1:8000, and is a secure context, which WebCodecs needs.
const HOST = "127.0.0.2";
const REPO = path.resolve(__dirname, "../../..");

module.exports = defineConfig({
    testDir: __dirname,
    // One backend with one preview at a time.
    workers: 1,
    timeout: 60000,
    use: {
        ...devices["Desktop Chrome"],
        viewport: { width: 1300, height: 1600 },
        baseURL: `http://${HOST}:13000`,
        trace: "retain-on-failure",
    },
    webServer: [
        {
            command: `python3 -m uvicorn multi_camera.backend.fastapi:app --host ${HOST} --port 8000`,
            url: `http://${HOST}:8000/api/v1/recording_status`,
            // The backend creates its SQLite file and session directories in ./data.
            cwd: fs.mkdtempSync(path.join(os.tmpdir(), "mct-e2e-")),
            env: {
                MCT_SIM_MODE: "1",
                MCT_PREVIEW_H264_ENCODER: "libx264",
                PYTHONPATH: [REPO, process.env.PYTHONPATH].filter(Boolean).join(path.delimiter),
            },
            reuseExistingServer: false,
        },
        {
            command: `npm run build && npx serve -s build -l tcp://${HOST}:13000 --no-clipboard`,
            url: `http://${HOST}:13000`,
            cwd: path.resolve(__dirname, ".."),
            // Not the rig of the developer's environment.
            env: { REACT_APP_BASE_URL: "localhost" },
            timeout: 180000,
            reuseExistingServer: false,
        },
    ],
});
