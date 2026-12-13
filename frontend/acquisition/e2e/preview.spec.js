// The camera preview of the built GUI, against the backend with simulated cameras.
const { test, expect } = require("@playwright/test");

const API = "http://127.0.0.2:8000/api/v1";
const GRID = [1440, 1080];
const SINGLE = [1080, 810];

// What MockFlirRecorder draws for one camera at pixel (512, 190) of its 1024x768 frame, which the
// moving square never covers.
const SAMPLE = { x: 512 / 1024, y: 190 / 768 };
const grayOf = (camera) => (Math.floor((512 + 190) / 8) + 60 * camera) % 256;

// Records the video sockets of the page and what its decoders do.
async function instrument(page) {
    const sockets = [];
    page.on("websocket", (ws) => {
        if (!ws.url().includes("/video_ws")) return;
        const socket = { url: ws.url(), closed: false, magics: new Set() };
        ws.on("framereceived", ({ payload }) => {
            socket.magics.add(payload.subarray(0, 2).toString("hex"));
        });
        ws.on("close", () => { socket.closed = true; });
        sockets.push(socket);
    });
    await page.addInitScript(() => {
        window.decoded = { frames: 0, errors: [] };
        const Native = window.VideoDecoder;
        if (Native === undefined) return;
        window.VideoDecoder = class extends Native {
            constructor({ output, error }) {
                super({
                    output: (frame) => { window.decoded.frames += 1; output(frame); },
                    error: (e) => { window.decoded.errors.push(String(e)); error(e); },
                });
            }
        };
    });
    return sockets;
}

async function startPreview(page) {
    await page.goto("/");
    await page.locator("#preview").click();
}

const canvas = (page) => page.locator("canvas.rounded");
const image = (page) => page.locator("#video_stream");
const closeZoom = (page) => page.getByRole("button", { name: "Close zoom" });

// The natural size of the canvas or image and the gray level of `points` (fractions of it).
const readPixels = (locator, points) => locator.evaluate((element, at) => {
    const width = element.naturalWidth || element.width;
    const height = element.naturalHeight || element.height;
    const copy = document.createElement("canvas");
    copy.width = width;
    copy.height = height;
    const context = copy.getContext("2d");
    context.drawImage(element, 0, 0);
    const grays = at.map(({ x, y }) =>
        context.getImageData(Math.round(x * width), Math.round(y * height), 1, 1).data[1]);
    return { size: [width, height], grays };
}, points);

async function expectPicture(locator, size, cameras) {
    const columns = Math.ceil(Math.sqrt(cameras.length));
    const points = cameras.map((_, i) => ({
        x: ((i % columns) + SAMPLE.x) / columns,
        y: (Math.floor(i / columns) + SAMPLE.y) / columns,
    }));
    await expect(async () => {
        const picture = await readPixels(locator, points);
        expect(picture.size).toEqual(size);
        picture.grays.forEach((gray, i) => {
            expect(Math.abs(gray - grayOf(cameras[i])), `camera ${cameras[i]}`).toBeLessThan(15);
        });
    }).toPass({ timeout: 10000 });
}

const expectGrid = (locator) => expectPicture(locator, GRID, [0, 1, 2, 3]);
const expectCamera = (locator, camera) => expectPicture(locator, SINGLE, [camera]);

// Clicks the middle of one tile of the 2x2 grid.
async function clickTile(locator, camera) {
    const box = await locator.boundingBox();
    await locator.click({
        position: {
            x: box.width * (camera % 2 ? 0.75 : 0.25),
            y: box.height * (camera > 1 ? 0.75 : 0.25),
        },
    });
}

const decoded = (page) => page.evaluate(() => window.decoded);

async function expectDecoding(page) {
    const before = (await decoded(page)).frames;
    await expect.poll(async () => (await decoded(page)).frames).toBeGreaterThan(before + 20);
    expect((await decoded(page)).errors).toEqual([]);
}

test.beforeEach(async ({ request }) => {
    // The preview button needs a participant.
    expect((await request.post(`${API}/session?subject_id=999999`)).ok()).toBe(true);
});

test.afterEach(async ({ request }) => {
    await request.post(`${API}/stop`);
    await expect.poll(async () => (await request.get(`${API}/recording_status`)).json()).toBe("Idle");
});

test("plays the H.264 mosaic with WebCodecs", async ({ page }) => {
    const sockets = await instrument(page);
    await startPreview(page);

    await expect(canvas(page)).toBeVisible();
    await expect(image(page)).toBeHidden();
    await expectGrid(canvas(page));
    await expectDecoding(page);

    // Live: the squares move.
    const picture = () => canvas(page).evaluate((c) => c.toDataURL());
    const before = await picture();
    await expect.poll(picture).not.toBe(before);

    expect(sockets).toHaveLength(1);
    expect(sockets[0].url).toBe("ws://127.0.0.2:8000/api/v1/video_ws?codec=auto");
    expect([...sockets[0].magics]).toEqual([Buffer.from("CV").toString("hex")]);
});

test("zooms into each camera and back without interrupting H.264", async ({ page }) => {
    const sockets = await instrument(page);
    await startPreview(page);
    await expectGrid(canvas(page));

    for (const camera of [0, 1, 2, 3]) {
        await clickTile(canvas(page), camera);
        await expectCamera(canvas(page), camera);
        await expectDecoding(page);
        // Zoomed in, another click changes nothing.
        await canvas(page).click();
        await expectCamera(canvas(page), camera);

        await closeZoom(page).click();
        await expectGrid(canvas(page));
        await expect(closeZoom(page)).toBeHidden();
        await expectDecoding(page);
    }

    // Neither a reconnection nor a fallback to JPEG.
    expect(sockets).toHaveLength(1);
    expect(sockets[0].closed).toBe(false);
    expect([...sockets[0].magics]).toEqual([Buffer.from("CV").toString("hex")]);
    await expect(image(page)).toBeHidden();
});

test("shows JPEG without WebCodecs, zoom included", async ({ page }) => {
    const errors = [];
    page.on("pageerror", (e) => errors.push(e));
    await page.addInitScript(() => { delete window.VideoDecoder; });
    const sockets = await instrument(page);
    await startPreview(page);

    await expectGrid(image(page));
    await expect(canvas(page)).toBeHidden();
    await clickTile(image(page), 2);
    await expectCamera(image(page), 2);
    await closeZoom(page).click();
    await expectGrid(image(page));

    expect(sockets).toHaveLength(1);
    expect(sockets[0].url).toBe("ws://127.0.0.2:8000/api/v1/video_ws");
    expect([...sockets[0].magics]).toEqual(["ffd8"]);
    expect(errors).toEqual([]);
});

test("falls back to JPEG when the browser cannot decode the stream", async ({ page }) => {
    await page.addInitScript(() => {
        VideoDecoder.prototype.configure = () => { throw new Error("not supported"); };
    });
    const sockets = await instrument(page);
    await startPreview(page);

    await expectGrid(image(page));
    await expect(canvas(page)).toBeHidden();
    expect(sockets.map((s) => s.url)).toEqual([
        "ws://127.0.0.2:8000/api/v1/video_ws?codec=auto",
        "ws://127.0.0.2:8000/api/v1/video_ws",
    ]);
    expect(sockets[0].closed).toBe(true);
});
