// Iris 360 for Forge
// A button under the gallery that opens the selected panorama in a 360° viewer. It works with any image twice as
// wide as tall, so a panorama upscaled in Extras opens too. No library: one WebGL2 shader.

(function () {
    const TABS = ["txt2img", "extras"];
    const MIN_WIDTH = 1024;
    const FOV = { min: 0.4, start: 1.4, max: 2.1 };  // radians, top to bottom
    const PITCH_LIMIT = 1.55;

    const VERTEX = `#version 300 es
        out vec2 point;
        void main() {
            point = vec2(gl_VertexID == 1 ? 3. : -1., gl_VertexID == 2 ? 3. : -1.);
            gl_Position = vec4(point, 0., 1.);
        }`;
    const FRAGMENT = `#version 300 es
        precision highp float;
        in vec2 point;
        out vec4 color;
        uniform sampler2D panorama;
        uniform vec2 angle;  // yaw, pitch
        uniform vec2 slope;  // half the view's width and height at distance 1
        uniform float lod;   // given, not derived: the derivatives jump at the seam and would draw a line there
        void main() {
            vec3 ray = normalize(vec3(point * slope, 1.));
            float c = cos(angle.y), s = sin(angle.y);
            ray = vec3(ray.x, c * ray.y + s * ray.z, c * ray.z - s * ray.y);
            float u = (atan(ray.x, ray.z) + angle.x) / 6.283185307 + .5;
            float v = .5 - asin(clamp(ray.y, -1., 1.)) / 3.141592654;
            color = vec4(textureLod(panorama, vec2(u, v), lod).rgb, 1.);
        }`;

    let viewer = null;  // built the first time it is opened

    const clamp = (value, low, high) => Math.min(high, Math.max(low, value));

    function element(tag, className, attributes = {}) {
        const node = document.createElement(tag);
        node.className = className;
        for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
        return node;
    }

    function createRenderer(canvas) {
        const gl = canvas.getContext("webgl2", { antialias: false });
        if (!gl) return null;

        const program = gl.createProgram();
        for (const [type, source] of [[gl.VERTEX_SHADER, VERTEX], [gl.FRAGMENT_SHADER, FRAGMENT]]) {
            const shader = gl.createShader(type);
            gl.shaderSource(shader, source);
            gl.compileShader(shader);
            gl.attachShader(program, shader);
        }
        gl.linkProgram(program);
        if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
            console.error("[Iris 360] viewer:", gl.getProgramInfoLog(program));
            return null;
        }
        gl.useProgram(program);
        const uniform = (name) => gl.getUniformLocation(program, name);
        const [angle, slope, lod] = [uniform("angle"), uniform("slope"), uniform("lod")];
        let texture = null;
        let width = 0;

        return {
            clear() {
                gl.deleteTexture(texture);
                texture = null;
            },
            load(image) {
                this.clear();
                const limit = gl.getParameter(gl.MAX_TEXTURE_SIZE);
                let source = image;
                width = image.naturalWidth;
                if (width > limit) {
                    source = document.createElement("canvas");
                    source.width = width = limit;
                    source.height = limit / 2;
                    source.getContext("2d").drawImage(image, 0, 0, source.width, source.height);
                }
                texture = gl.createTexture();
                gl.bindTexture(gl.TEXTURE_2D, texture);
                gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);
                gl.generateMipmap(gl.TEXTURE_2D);
                gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
                gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
                gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
            },
            draw({ yaw, pitch, fov }) {
                if (!texture || !canvas.clientHeight) return;
                const ratio = window.devicePixelRatio || 1;
                const size = [Math.round(canvas.clientWidth * ratio), Math.round(canvas.clientHeight * ratio)];
                if (canvas.width !== size[0] || canvas.height !== size[1]) [canvas.width, canvas.height] = size;
                const half = Math.tan(fov / 2);
                gl.viewport(0, 0, size[0], size[1]);
                gl.uniform2f(angle, yaw, pitch);
                gl.uniform2f(slope, half * size[0] / size[1], half);
                gl.uniform1f(lod, Math.max(0, Math.log2((width / (2 * Math.PI)) * (2 * half / size[1]))));
                gl.drawArrays(gl.TRIANGLES, 0, 3);
            },
        };
    }

    function createViewer() {
        const root = element("div", "iris360-viewer", {
            role: "dialog", "aria-modal": "true", "aria-label": "360° view", tabindex: "-1",
        });
        const canvas = element("canvas", "iris360-canvas");
        const message = element("div", "iris360-message");
        const bar = element("div", "iris360-bar");
        const full = element("button", "iris360-control", { type: "button", title: "Full screen (F)" });
        const exit = element("button", "iris360-control", { type: "button", title: "Close (Esc)" });
        full.textContent = "Full screen";
        exit.textContent = "Close";
        bar.append(full, exit);
        root.append(canvas, message, bar);
        document.body.append(root);

        const renderer = createRenderer(canvas);
        const view = { yaw: 0, pitch: 0, fov: FOV.start };
        let opener = null;
        let request = 0;  // the image asked for last: one that loads after closing, or after another, is dropped
        let drag = null;

        const draw = () => renderer?.draw(view);
        const turn = (yaw, pitch) => {
            view.yaw = (view.yaw + yaw) % (2 * Math.PI);
            view.pitch = clamp(view.pitch + pitch, -PITCH_LIMIT, PITCH_LIMIT);
            draw();
        };
        const zoom = (factor) => {
            view.fov = clamp(view.fov * factor, FOV.min, FOV.max);
            draw();
        };
        const toggleFull = () => {
            if (document.fullscreenElement) document.exitFullscreen();
            else root.requestFullscreen?.().catch(() => {});
        };

        function close() {
            request++;
            drag = null;
            if (document.fullscreenElement === root) document.exitFullscreen();
            root.classList.remove("iris360-visible");
            renderer?.clear();
            opener?.focus();
        }

        function open(source, button) {
            const current = ++request;
            opener = button;
            Object.assign(view, { yaw: 0, pitch: 0, fov: FOV.start });
            root.classList.add("iris360-visible");
            root.focus();
            if (!renderer) {
                message.textContent = "This browser cannot open the 360° view: WebGL2 is off.";
                return;
            }
            message.textContent = "Loading…";
            const image = new Image();
            image.onload = () => {
                if (current !== request) return;
                renderer.load(image);
                message.textContent = "Drag to look around, scroll to zoom";
                draw();
            };
            image.onerror = () => {
                if (current === request) message.textContent = "The image could not be loaded.";
            };
            image.src = source;
        }

        const keys = {
            Escape: close,
            ArrowLeft: () => turn(-0.1, 0),
            ArrowRight: () => turn(0.1, 0),
            ArrowUp: () => turn(0, 0.1),
            ArrowDown: () => turn(0, -0.1),
            "+": () => zoom(0.9),
            "=": () => zoom(0.9),
            "-": () => zoom(1.1),
            f: toggleFull,
            F: toggleFull,
        };
        root.addEventListener("keydown", (event) => {
            event.stopPropagation();  // Forge's own shortcuts stay out while the viewer is open
            if (event.key === "Tab") {
                event.preventDefault();
                (document.activeElement === full ? exit : full).focus();
            } else if (keys[event.key] && !event.ctrlKey && !event.metaKey && !event.altKey) {
                event.preventDefault();
                keys[event.key]();
            }
        });
        canvas.addEventListener("pointerdown", (event) => {
            if (drag) return;
            drag = { id: event.pointerId, x: event.clientX, y: event.clientY };
            canvas.setPointerCapture(event.pointerId);
        });
        canvas.addEventListener("pointermove", (event) => {
            if (drag?.id !== event.pointerId) return;
            const scale = view.fov / canvas.clientHeight;
            turn((drag.x - event.clientX) * scale, (event.clientY - drag.y) * scale);
            drag.x = event.clientX;
            drag.y = event.clientY;
        });
        for (const name of ["pointerup", "pointercancel"]) {
            canvas.addEventListener(name, (event) => {
                if (drag?.id === event.pointerId) drag = null;
            });
        }
        canvas.addEventListener("wheel", (event) => {
            event.preventDefault();
            zoom(Math.exp(clamp(event.deltaY, -200, 200) * 0.001));
        }, { passive: false });
        full.addEventListener("click", toggleFull);
        exit.addEventListener("click", close);
        new ResizeObserver(draw).observe(canvas);

        return { open };
    }

    /** The image the gallery of a tab shows large, or its only one. */
    function selectedImage(gallery) {
        const large = gallery.querySelector('img[data-testid="detailed-image"], [data-testid="detailed-image"] img, .preview .media-button img');
        if (large) return large;
        const all = gallery.querySelectorAll("img");
        return all.length === 1 ? all[0] : null;
    }

    const isPanorama = (image) =>
        Boolean(image) && image.naturalWidth >= MIN_WIDTH && image.naturalWidth === 2 * image.naturalHeight;

    function mount(tab) {
        const app = gradioApp();
        const gallery = app.querySelector(`#${tab}_gallery`);
        const row = app.querySelector(`#image_buttons_${tab}`);
        if (!gallery || !row) return;

        let button = row.querySelector(".iris360-open");
        if (!button) {
            const sibling = row.querySelector("button");
            button = element("button", `${sibling?.className ?? ""} iris360-open`, {
                type: "button", title: "Open the panorama in the 360° view", "aria-label": "360° view",
            });
            button.textContent = "🌐";
            button.addEventListener("click", () => {
                const image = selectedImage(app.querySelector(`#${tab}_gallery`) ?? gallery);
                if (!isPanorama(image)) return;
                viewer ??= createViewer();
                viewer.open(image.currentSrc || image.src, button);
            });
            row.append(button);
        }
        const refresh = () => {
            button.style.display = isPanorama(selectedImage(gallery)) ? "" : "none";
        };
        if (!gallery.dataset.iris360) {
            gallery.dataset.iris360 = "ready";
            // load does not bubble, but it can be captured: it covers a new image and a change of selection
            gallery.addEventListener("load", refresh, true);
        }
        refresh();
    }

    const mountAll = () => TABS.forEach(mount);
    onUiLoaded(mountAll);
    onAfterUiUpdate(mountAll);
})();
