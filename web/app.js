import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

/**
 * EPIPOLAR WORLD 3D - Photogrammetry & StreetView WebGL Engine
 *
 * OpenCV <-> Three.js Coordinate Contract:
 *  - World space is gravity-aligned with +Y up (matching Three.js).
 *  - Camera extrinsics store OpenCV world->camera (X_c = R * X_w + t).
 *  - Camera world axes are the ROWS of R:
 *      right   =  R^T e_x = ( R[0][0],  R[0][1],  R[0][2])
 *      up      = -R^T e_y = (-R[1][0], -R[1][1], -R[1][2])  (OpenCV +Y is down)
 *      forward =  R^T e_z = ( R[2][0],  R[2][1],  R[2][2])  (OpenCV +Z is forward)
 *  - Three.js camera looks along local -Z, so rotation matrix is:
 *      M = makeBasis(right, up, -forward)  (det = +1)
 */

class EpipolarEngine {
    constructor() {
        this.scene = null;
        this.camera = null;
        this.renderer = null;
        this.controls = null;
        this.gridHelper = null;
        this.resizeObserver = null;
        this.raycaster = new THREE.Raycaster();
        this.mouse = new THREE.Vector2();

        // State
        this.datasets = [];
        this.currentSceneData = null;
        this.sceneId = '';
        this.isStreetViewActive = false;
        this.activeCameraIndex = -1;
        this.selectedUploadFiles = [];
        this.pointerDownPos = { x: 0, y: 0 };
        this.defaultOrbitPos = new THREE.Vector3(18, 12, 18);
        this.defaultOrbitTarget = new THREE.Vector3(0, 3, 0);

        // Smooth camera pose-warp animation state
        this.poseAnim = null;

        // Scene Layers
        this.layers = {
            dense: null,
            sparse: null,
            facades: new THREE.Group(),
            frustums: new THREE.Group(),
            frustumHits: new THREE.Group()
        };

        this.initDOM();
        this.initThree();
        this.bindEvents();
        this.startLoop();
        this.loadInitialData();
    }

    initDOM() {
        this.dom = {
            sceneSelect: document.getElementById('scene-select'),
            btnReconstruct: document.getElementById('btn-reconstruct'),
            btnUpload: document.getElementById('btn-upload'),
            statusBanner: document.getElementById('status-banner'),
            tabBtns: document.querySelectorAll('.tab-btn'),
            tabContents: document.querySelectorAll('.tab-content'),
            viewport: document.getElementById('viewport-3d'),
            svOverlay: document.getElementById('streetview-overlay'),
            svImage: document.getElementById('sv-image-render'),
            svCameraLabel: document.getElementById('sv-camera-label'),
            btnPrevSv: document.getElementById('btn-prev-sv'),
            btnNextSv: document.getElementById('btn-next-sv'),
            btnExitSv: document.getElementById('btn-exit-sv'),
            telemetry: {
                name: document.getElementById('m-scene-name'),
                cams: document.getElementById('m-cams'),
                sparse: document.getElementById('m-sparse'),
                dense: document.getElementById('m-dense'),
                reproj: document.getElementById('m-reproj'),
                sampson: document.getElementById('m-sampson'),
                dihedral: document.getElementById('m-dihedral')
            },
            controls: {
                dense: document.getElementById('chk-dense'),
                sparse: document.getElementById('chk-sparse'),
                facades: document.getElementById('chk-facades'),
                frustums: document.getElementById('chk-frustums'),
                grid: document.getElementById('chk-grid'),
                ptSize: document.getElementById('rng-ptsize'),
                ptSizeVal: document.getElementById('val-ptsize'),
                svOpacity: document.getElementById('rng-sv-opacity'),
                svOpacityVal: document.getElementById('val-sv-opacity'),
                btnResetCam: document.getElementById('btn-reset-cam'),
                linkPly: document.getElementById('link-ply'),
                linkGlb: document.getElementById('link-glb')
            },
            filmstrip: document.getElementById('camera-filmstrip'),
            uploadModal: document.getElementById('upload-modal'),
            uploadName: document.getElementById('upload-name'),
            dropZone: document.getElementById('drop-zone'),
            fileInput: document.getElementById('file-input'),
            fileList: document.getElementById('file-list'),
            btnCloseModal: document.getElementById('btn-close-modal'),
            btnRunUpload: document.getElementById('btn-run-upload'),
            loading: document.getElementById('loading-overlay'),
            loadingText: document.getElementById('loading-text')
        };
    }

    initThree() {
        this.scene = new THREE.Scene();
        this.scene.background = new THREE.Color(0x070a10);
        this.scene.fog = new THREE.FogExp2(0x070a10, 0.004);

        const rect = this.dom.viewport.getBoundingClientRect();
        const width = Math.max(rect.width, 320);
        const height = Math.max(rect.height, 240);

        this.camera = new THREE.PerspectiveCamera(45, width / height, 0.05, 2000);
        this.camera.position.copy(this.defaultOrbitPos);

        this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
        this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
        this.renderer.setSize(width, height, false);
        this.renderer.outputColorSpace = THREE.SRGBColorSpace;
        this.dom.viewport.insertBefore(this.renderer.domElement, this.dom.viewport.firstChild);

        this.controls = new OrbitControls(this.camera, this.renderer.domElement);
        this.controls.enableDamping = true;
        this.controls.dampingFactor = 0.06;
        this.controls.target.copy(this.defaultOrbitTarget);

        const ambientLight = new THREE.AmbientLight(0xffffff, 1.0);
        this.scene.add(ambientLight);

        this.gridHelper = new THREE.GridHelper(60, 40, 0x334155, 0x1e293b);
        this.gridHelper.name = 'ground_grid';
        this.gridHelper.visible = this.dom.controls.grid.checked;
        this.scene.add(this.gridHelper);

        this.layers.facades.visible = this.dom.controls.facades.checked;
        this.layers.frustums.visible = this.dom.controls.frustums.checked;
        this.layers.frustumHits.visible = this.dom.controls.frustums.checked;
        this.scene.add(this.layers.facades);
        this.scene.add(this.layers.frustums);
        this.scene.add(this.layers.frustumHits);

        // P1-7: ResizeObserver bound to #viewport-3d so WebGL canvas & raycasting match 1:1
        this.resizeObserver = new ResizeObserver(() => this.onViewportResize());
        this.resizeObserver.observe(this.dom.viewport);
    }

    bindEvents() {
        // Tab Switching
        this.dom.tabBtns.forEach(btn => {
            btn.addEventListener('click', (e) => {
                this.switchTab(e.currentTarget.dataset.tab);
            });
        });

        // Layer Checkboxes (null-safe before scene load)
        this.dom.controls.dense.addEventListener('change', (e) => {
            if (this.layers.dense) this.layers.dense.visible = e.target.checked;
        });
        this.dom.controls.sparse.addEventListener('change', (e) => {
            if (this.layers.sparse) this.layers.sparse.visible = e.target.checked;
        });
        this.dom.controls.facades.addEventListener('change', (e) => {
            this.layers.facades.visible = e.target.checked;
        });
        this.dom.controls.frustums.addEventListener('change', (e) => {
            this.layers.frustums.visible = e.target.checked;
            this.layers.frustumHits.visible = e.target.checked;
        });
        this.dom.controls.grid.addEventListener('change', (e) => {
            if (this.gridHelper) this.gridHelper.visible = e.target.checked;
        });

        // Point Size Slider (P1-5)
        this.dom.controls.ptSize.addEventListener('input', (e) => {
            const val = parseFloat(e.target.value);
            this.dom.controls.ptSizeVal.textContent = val.toFixed(2);
            if (this.layers.dense) this.layers.dense.material.size = val;
            if (this.layers.sparse) this.layers.sparse.material.size = val * 1.5;
        });

        // Live StreetView Opacity Blend (P0-10)
        this.dom.controls.svOpacity.addEventListener('input', (e) => {
            const val = parseFloat(e.target.value);
            this.dom.controls.svOpacityVal.textContent = `${Math.round(val * 100)}%`;
            this.dom.svImage.style.opacity = String(val);
        });

        // Reset Camera & Export Downloads (P0-10)
        this.dom.controls.btnResetCam.addEventListener('click', () => this.resetOrbitCamera());
        this.dom.controls.linkPly.addEventListener('click', () => this.downloadArtifact('world.ply'));
        this.dom.controls.linkGlb.addEventListener('click', () => this.downloadArtifact('world.glb'));

        // Scene Selection & Reconstruction Trigger (P0-10)
        this.dom.sceneSelect.addEventListener('change', (e) => {
            const id = e.target.value;
            if (id) this.loadScene(id);
        });
        this.dom.btnReconstruct.addEventListener('click', () => this.reconstructSelectedDataset());

        // StreetView Navigation Controls
        this.dom.btnExitSv.addEventListener('click', () => this.exitStreetView());
        this.dom.btnPrevSv.addEventListener('click', () => this.stepStreetView(-1));
        this.dom.btnNextSv.addEventListener('click', () => this.stepStreetView(1));

        window.addEventListener('keydown', (e) => {
            if (!this.isStreetViewActive) return;
            if (e.key === 'Escape') this.exitStreetView();
            else if (e.key === 'ArrowLeft') this.stepStreetView(-1);
            else if (e.key === 'ArrowRight') this.stepStreetView(1);
        });

        // Raycast Frustum Click (works in both Orbit and StreetView modes without hijacking drags)
        this.renderer.domElement.addEventListener('pointerdown', (e) => {
            this.pointerDownPos = { x: e.clientX, y: e.clientY };
        });
        this.renderer.domElement.addEventListener('pointerup', (e) => {
            const dx = e.clientX - this.pointerDownPos.x;
            const dy = e.clientY - this.pointerDownPos.y;
            if (Math.hypot(dx, dy) < 6) {
                this.onCanvasClick(e);
            }
        });

        // Upload Modal & Drop Zone (P0-10)
        this.dom.btnUpload.addEventListener('click', () => {
            this.dom.uploadModal.style.display = 'flex';
        });
        this.dom.btnCloseModal.addEventListener('click', () => {
            this.dom.uploadModal.style.display = 'none';
        });
        this.dom.dropZone.addEventListener('click', () => this.dom.fileInput.click());
        this.dom.dropZone.addEventListener('keydown', (e) => {
            if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault();
                this.dom.fileInput.click();
            }
        });
        this.dom.dropZone.addEventListener('dragover', (e) => {
            e.preventDefault();
            this.dom.dropZone.classList.add('drag-over');
        });
        this.dom.dropZone.addEventListener('dragleave', () => {
            this.dom.dropZone.classList.remove('drag-over');
        });
        this.dom.dropZone.addEventListener('drop', (e) => {
            e.preventDefault();
            this.dom.dropZone.classList.remove('drag-over');
            if (e.dataTransfer?.files?.length) {
                this.setUploadFiles(Array.from(e.dataTransfer.files));
            }
        });
        this.dom.fileInput.addEventListener('change', (e) => {
            if (e.target.files?.length) {
                this.setUploadFiles(Array.from(e.target.files));
            }
        });
        this.dom.btnRunUpload.addEventListener('click', () => this.submitUploadReconstruction());
    }

    showStatus(message, isInfo = false) {
        if (!message) {
            this.dom.statusBanner.style.display = 'none';
            this.dom.statusBanner.textContent = '';
            return;
        }
        this.dom.statusBanner.textContent = message;
        this.dom.statusBanner.classList.toggle('info', isInfo);
        this.dom.statusBanner.style.display = 'block';
    }

    setUploadFiles(files) {
        this.selectedUploadFiles = files.filter(f => /\.(jpe?g|png)$/i.test(f.name));
        this.dom.fileList.innerHTML = '';
        this.selectedUploadFiles.forEach(f => {
            const li = document.createElement('li');
            li.textContent = `${f.name} (${(f.size / 1024).toFixed(0)} KB)`;
            this.dom.fileList.appendChild(li);
        });
    }

    async loadInitialData(autoLoad = true) {
        this.showStatus('');
        try {
            const [dsRes, scRes] = await Promise.all([
                fetch('/api/datasets'),
                fetch('/api/scenes')
            ]);
            if (!dsRes.ok) throw new Error(`Dataset catalog HTTP ${dsRes.status}`);
            const datasets = await dsRes.json();
            const scenes = scRes.ok ? await scRes.json() : [];
            this.datasets = datasets;

            this.dom.sceneSelect.innerHTML = '';
            const seen = new Set();

            datasets.forEach(ds => {
                seen.add(ds.id);
                const opt = document.createElement('option');
                opt.value = ds.id;
                const badge = ds.reconstructed ? 'Ready' : 'Not Reconstructed';
                opt.textContent = `${ds.name} (${ds.num_images} imgs · ${badge})`;
                this.dom.sceneSelect.appendChild(opt);
            });

            scenes.forEach(sc => {
                if (seen.has(sc.scene_id)) return;
                const opt = document.createElement('option');
                opt.value = sc.scene_id;
                const nCams = sc.metrics?.num_registered ?? 0;
                opt.textContent = `${sc.name} (${nCams} cams · Ready)`;
                this.dom.sceneSelect.appendChild(opt);
            });

            if (autoLoad) {
                const preferred = datasets.find(d => d.id === 'flatiron_nyc' && d.reconstructed)
                    || datasets.find(d => d.reconstructed)
                    || (scenes[0] ? { id: scenes[0].scene_id } : datasets[0]);

                if (preferred) {
                    this.dom.sceneSelect.value = preferred.id;
                    await this.loadScene(preferred.id);
                }
            }
        } catch (err) {
            this.showStatus(`Failed to connect to EpipolarWorld3D API: ${err.message}`);
            console.error('loadInitialData failed:', err);
        }
    }

    async loadScene(sceneId) {
        this.showStatus('');
        this.exitStreetView(true);
        this.showLoading(true, `Loading ${sceneId}...`);

        try {
            const res = await fetch(`/api/scenes/${encodeURIComponent(sceneId)}`);
            if (!res.ok) {
                const payload = await res.json().catch(() => ({}));
                const detail = payload.detail || `HTTP ${res.status}`;
                // P1-N2: Do not mutate this.sceneId on failed load; clear stale scene on 404
                if (res.status === 404) {
                    this.clearScene();
                    this.currentSceneData = null;
                    this.sceneId = '';
                    this.showStatus(`Scene "${sceneId}" is not yet reconstructed. Click "Reconstruct Selected" to build it.`, true);
                } else {
                    this.showStatus(`Error loading scene "${sceneId}": ${detail}`);
                }
                return;
            }
            const data = await res.json();
            this.sceneId = sceneId;
            await this.processSceneData(data);
        } catch (e) {
            this.showStatus(`Network error loading scene "${sceneId}": ${e.message}`);
            console.error('loadScene failed:', e);
        } finally {
            this.showLoading(false);
        }
    }

    async reconstructSelectedDataset() {
        const datasetId = this.dom.sceneSelect.value;
        if (!datasetId) return;
        this.showStatus('');
        this.exitStreetView(true);
        this.showLoading(true, `Running Epipolar SfM + Bundle Adjustment + Dense Stereo on ${datasetId}...`);

        try {
            const res = await fetch(`/api/reconstruct/dataset/${encodeURIComponent(datasetId)}`, {
                method: 'POST'
            });
            const payload = await res.json().catch(() => ({}));
            if (!res.ok) {
                throw new Error(payload.detail || `HTTP ${res.status}`);
            }
            const targetId = payload.scene_id || datasetId;
            // P1-N7: Refresh dropdown without double-loading the default scene
            await this.loadInitialData(false);
            this.dom.sceneSelect.value = targetId;
            await this.loadScene(targetId);
        } catch (e) {
            this.showStatus(`Reconstruction failed: ${e.message}`);
            console.error('reconstructSelectedDataset failed:', e);
        } finally {
            this.showLoading(false);
        }
    }

    async submitUploadReconstruction() {
        if (this.selectedUploadFiles.length < 2) {
            this.showStatus('Please select at least 2 multi-angle JPG or PNG photos to reconstruct.');
            return;
        }
        const formData = new FormData();
        const name = (this.dom.uploadName.value || 'Uploaded_World').trim();
        // P1-N1: Match server Form parameter name 'scene_name'
        formData.append('scene_name', name);
        this.selectedUploadFiles.forEach(file => formData.append('files', file));

        this.dom.uploadModal.style.display = 'none';
        this.showStatus('');
        this.showLoading(true, `Uploading ${this.selectedUploadFiles.length} photos & solving Epipolar SfM...`);

        try {
            const res = await fetch('/api/reconstruct/upload', {
                method: 'POST',
                body: formData
            });
            const payload = await res.json().catch(() => ({}));
            if (!res.ok) {
                throw new Error(payload.detail || `HTTP ${res.status}`);
            }
            const newId = payload.scene_id;
            await this.loadInitialData(false);
            this.dom.sceneSelect.value = newId;
            await this.loadScene(newId);
        } catch (e) {
            this.showStatus(`Upload reconstruction failed: ${e.message}`);
            console.error('submitUploadReconstruction failed:', e);
        } finally {
            this.showLoading(false);
        }
    }

    downloadArtifact(filename) {
        if (!this.sceneId) return;
        const a = document.createElement('a');
        a.href = `/outputs/${encodeURIComponent(this.sceneId)}/${encodeURIComponent(filename)}`;
        a.download = `${this.sceneId}_${filename}`;
        document.body.appendChild(a);
        a.click();
        a.remove();
    }

    assetUrl(relPath) {
        if (!relPath || !this.sceneId) return null;
        if (relPath.startsWith('http://') || relPath.startsWith('https://') || relPath.startsWith('/')) {
            return relPath;
        }
        // P1-N3: Percent-encode every path segment to support filenames with %, #, spaces, etc.
        const encodedRel = relPath.split('/').map(seg => encodeURIComponent(seg)).join('/');
        return `/outputs/${encodeURIComponent(this.sceneId)}/${encodedRel}`;
    }

    async processSceneData(data) {
        this.currentSceneData = data;
        this.clearScene();

        const m = data.metrics || {};
        this.dom.telemetry.name.textContent = data.name || this.sceneId;
        this.dom.telemetry.cams.textContent = `${m.num_registered ?? 0} / ${m.num_images ?? 0}`;
        this.dom.telemetry.sparse.textContent = String(m.num_sparse_points ?? 0);
        this.dom.telemetry.dense.textContent = String(m.num_dense_points ?? 0);
        this.dom.telemetry.reproj.textContent = Number.isFinite(m.mean_reproj_error_px)
            ? m.mean_reproj_error_px.toFixed(3) : 'N/A';
        this.dom.telemetry.sampson.textContent = Number.isFinite(m.mean_sampson_error_px)
            ? m.mean_sampson_error_px.toFixed(3) : 'N/A';
        this.dom.telemetry.dihedral.textContent = (m.wedge_dihedral_deg != null && Number.isFinite(m.wedge_dihedral_deg))
            ? `${m.wedge_dihedral_deg.toFixed(1)}°` : 'N/A';

        const ptSize = parseFloat(this.dom.controls.ptSize.value) || 0.08;
        const tmpColor = new THREE.Color();
        const bounds = new THREE.Box3();

        // 1. Dense Point Cloud (P1-4: convert sRGB byte colors to linear space)
        const posArr = data.dense_points?.xyz || [];
        const colArr = data.dense_points?.rgb || [];
        if (posArr.length > 0) {
            const count = posArr.length;
            const vertices = new Float32Array(count * 3);
            const colors = new Float32Array(count * 3);
            for (let i = 0; i < count; i++) {
                const x = posArr[i][0], y = posArr[i][1], z = posArr[i][2];
                vertices[i * 3] = x;
                vertices[i * 3 + 1] = y;
                vertices[i * 3 + 2] = z;
                bounds.expandByPoint(new THREE.Vector3(x, y, z));

                const rgb = colArr[i] || [200, 200, 200];
                tmpColor.setRGB(rgb[0] / 255, rgb[1] / 255, rgb[2] / 255, THREE.SRGBColorSpace);
                colors[i * 3] = tmpColor.r;
                colors[i * 3 + 1] = tmpColor.g;
                colors[i * 3 + 2] = tmpColor.b;
            }
            const denseGeo = new THREE.BufferGeometry();
            denseGeo.setAttribute('position', new THREE.BufferAttribute(vertices, 3));
            denseGeo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
            const denseMat = new THREE.PointsMaterial({
                size: ptSize,
                vertexColors: true,
                sizeAttenuation: true
            });
            this.layers.dense = new THREE.Points(denseGeo, denseMat);
            this.layers.dense.visible = this.dom.controls.dense.checked;
            this.scene.add(this.layers.dense);
        }

        // 2. Sparse Epipolar Tracks (Cyan Glow)
        const sPosArr = data.sparse_points?.xyz || [];
        if (sPosArr.length > 0) {
            const sCount = sPosArr.length;
            const sVertices = new Float32Array(sCount * 3);
            for (let i = 0; i < sCount; i++) {
                const x = sPosArr[i][0], y = sPosArr[i][1], z = sPosArr[i][2];
                sVertices[i * 3] = x;
                sVertices[i * 3 + 1] = y;
                sVertices[i * 3 + 2] = z;
                bounds.expandByPoint(new THREE.Vector3(x, y, z));
            }
            const sparseGeo = new THREE.BufferGeometry();
            sparseGeo.setAttribute('position', new THREE.BufferAttribute(sVertices, 3));
            const sparseMat = new THREE.PointsMaterial({
                color: 0x38bdf8,
                size: ptSize * 1.5,
                transparent: true,
                opacity: 0.85,
                sizeAttenuation: true
            });
            this.layers.sparse = new THREE.Points(sparseGeo, sparseMat);
            this.layers.sparse.visible = this.dom.controls.sparse.checked;
            this.scene.add(this.layers.sparse);
        }

        // 3. Orthographic Textured Facade Planes (P0-5 UV attribute + P0-6 URL prefix & null guard)
        const texLoader = new THREE.TextureLoader();
        (data.planes || []).forEach(p => {
            const texUrl = this.assetUrl(p.texture_file);
            if (!texUrl || !p.bounds_uv) return;

            const u = new THREE.Vector3(...p.u_axis);
            const v = new THREE.Vector3(...p.v_axis);
            const origin = new THREE.Vector3(...p.origin);
            const [umin, umax, vmin, vmax] = p.bounds_uv;

            const c1 = origin.clone().addScaledVector(u, umin).addScaledVector(v, vmin);
            const c2 = origin.clone().addScaledVector(u, umax).addScaledVector(v, vmin);
            const c3 = origin.clone().addScaledVector(u, umax).addScaledVector(v, vmax);
            const c4 = origin.clone().addScaledVector(u, umin).addScaledVector(v, vmax);

            const geometry = new THREE.BufferGeometry().setFromPoints([c1, c2, c3, c4]);
            // Matches extract_orthographic_facade (row 0 = v_max) under Three.js default flipY=true
            geometry.setAttribute('uv', new THREE.Float32BufferAttribute([0, 0, 1, 0, 1, 1, 0, 1], 2));
            geometry.setIndex([0, 1, 2, 0, 2, 3]);
            geometry.computeVertexNormals();

            const texture = texLoader.load(texUrl);
            texture.colorSpace = THREE.SRGBColorSpace;

            const material = new THREE.MeshBasicMaterial({
                map: texture,
                side: THREE.DoubleSide,
                transparent: true,
                opacity: 0.9
            });
            const mesh = new THREE.Mesh(geometry, material);
            this.layers.facades.add(mesh);
        });

        // 4. Camera Frustums & Filmstrip (P0-1 rows of R, P0-6 asset URLs, P1-3 complete 16-index wireframe)
        const cameras = data.cameras || [];
        cameras.forEach((cam, idx) => {
            const { wireframe, hitMesh } = this.createFrustum(cam, idx);
            this.layers.frustums.add(wireframe);
            this.layers.frustumHits.add(hitMesh);

            const thumb = document.createElement('div');
            thumb.className = 'filmstrip-item';
            thumb.dataset.index = String(idx);
            const imgUrl = this.assetUrl(cam.undistorted_url || cam.original_url);
            const img = document.createElement('img');
            if (imgUrl) img.src = imgUrl;
            img.alt = cam.name || `Cam ${idx}`;
            const lbl = document.createElement('span');
            lbl.className = 'filmstrip-label';
            lbl.textContent = `#${idx} ${(cam.name || '').replace(/\.[^.]+$/, '')}`;
            thumb.appendChild(img);
            thumb.appendChild(lbl);
            thumb.addEventListener('click', () => this.enterStreetView(idx));
            this.dom.filmstrip.appendChild(thumb);
        });

        // 5. Compute robust outlier-resistant orbit framing centered on reconstructed world + cameras
        this.frameScene(posArr.length > 0 ? posArr : sPosArr, cameras);

        // 6. Populate Epipolar & Rectified/Facade tabs
        this.populateSecondaryTabs(data);
    }

    frameScene(ptsArr, cameras) {
        const center = new THREE.Vector3(0, 2, 0);
        let radius = 12;

        if (ptsArr && ptsArr.length > 0) {
            // Subsample up to 2000 points and compute robust median center + 85th percentile radius
            const step = Math.max(1, Math.floor(ptsArr.length / 2000));
            const xs = [], ys = [], zs = [];
            for (let i = 0; i < ptsArr.length; i += step) {
                xs.push(ptsArr[i][0]);
                ys.push(ptsArr[i][1]);
                zs.push(ptsArr[i][2]);
            }
            xs.sort((a, b) => a - b);
            ys.sort((a, b) => a - b);
            zs.sort((a, b) => a - b);
            const mid = Math.floor(xs.length / 2);
            center.set(xs[mid], ys[mid], zs[mid]);

            const dists = [];
            for (let i = 0; i < ptsArr.length; i += step) {
                const dx = ptsArr[i][0] - center.x;
                const dy = ptsArr[i][1] - center.y;
                const dz = ptsArr[i][2] - center.z;
                dists.push(Math.hypot(dx, dy, dz));
            }
            dists.sort((a, b) => a - b);
            const p85 = dists[Math.min(dists.length - 1, Math.floor(dists.length * 0.85))] || 8;
            radius = Math.max(4, Math.min(p85, 35));
        }

        // Compute average camera direction to frame from the front of the building
        const camDir = new THREE.Vector3();
        if (cameras.length > 0) {
            cameras.forEach(c => {
                camDir.add(new THREE.Vector3(...c.center).sub(center));
            });
            camDir.divideScalar(cameras.length);
            camDir.y = Math.max(camDir.y, radius * 0.25);
        }
        if (camDir.lengthSq() < 1e-4) {
            camDir.set(1, 0.5, 1);
        }
        camDir.normalize();

        this.defaultOrbitTarget.copy(center);
        this.defaultOrbitPos.copy(center).addScaledVector(camDir, radius * 2.1);
        this.resetOrbitCamera();
    }

    resetOrbitCamera() {
        this.exitStreetView(true);
        this.poseAnim = null;
        this.camera.fov = 45;
        const rect = this.dom.viewport.getBoundingClientRect();
        this.camera.aspect = Math.max(rect.width, 1) / Math.max(rect.height, 1);
        this.camera.updateProjectionMatrix();
        this.camera.position.copy(this.defaultOrbitPos);
        this.controls.target.copy(this.defaultOrbitTarget);
        this.controls.enabled = true;
        this.controls.update();
    }

    getCameraBasis(cam) {
        const R = cam.R;
        // P0-1: OpenCV world->camera rows are camera axes in world coordinates
        const right = new THREE.Vector3(R[0][0], R[0][1], R[0][2]).normalize();
        const up = new THREE.Vector3(-R[1][0], -R[1][1], -R[1][2]).normalize();
        const forward = new THREE.Vector3(R[2][0], R[2][1], R[2][2]).normalize();
        const rotMatrix = new THREE.Matrix4().makeBasis(right, up, forward.clone().negate());
        const quaternion = new THREE.Quaternion().setFromRotationMatrix(rotMatrix);
        return { right, up, forward, quaternion };
    }

    createFrustum(cam, idx) {
        const center = new THREE.Vector3(...cam.center);
        const { right, up, forward } = this.getCameraBasis(cam);

        const intr = cam.intrinsics_undistorted || cam.intrinsics || { width: 1280, height: 960, fx: 1000, fy: 1000 };
        const depth = 1.6;
        const halfH = depth * (intr.height / (2 * Math.max(intr.fy || 1000, 1)));
        const halfW = depth * (intr.width / (2 * Math.max(intr.fx || 1000, 1)));

        const pts = [
            center.clone().addScaledVector(right, -halfW).addScaledVector(up, -halfH).addScaledVector(forward, depth),
            center.clone().addScaledVector(right, halfW).addScaledVector(up, -halfH).addScaledVector(forward, depth),
            center.clone().addScaledVector(right, halfW).addScaledVector(up, halfH).addScaledVector(forward, depth),
            center.clone().addScaledVector(right, -halfW).addScaledVector(up, halfH).addScaledVector(forward, depth),
            center.clone()
        ];

        // P1-3: All 8 edges (4 image-plane perimeter + 4 pyramid rays)
        const geometry = new THREE.BufferGeometry().setFromPoints(pts);
        geometry.setIndex([0, 1, 1, 2, 2, 3, 3, 0, 0, 4, 1, 4, 2, 4, 3, 4]);
        const material = new THREE.LineBasicMaterial({ color: 0x38bdf8 });
        const wireframe = new THREE.LineSegments(geometry, material);
        wireframe.userData = { cameraIndex: idx };

        // Clickable hit sphere at camera optical center for reliable Orbit-mode clicking
        const hitGeo = new THREE.SphereGeometry(0.42, 10, 10);
        const hitMat = new THREE.MeshBasicMaterial({
            color: 0x38bdf8,
            transparent: true,
            opacity: 0.35
        });
        const hitMesh = new THREE.Mesh(hitGeo, hitMat);
        hitMesh.position.copy(center);
        hitMesh.userData = { cameraIndex: idx };

        return { wireframe, hitMesh };
    }

    applyStreetViewProjection(camData) {
        const intr = camData.intrinsics_undistorted || camData.intrinsics;
        const rect = this.dom.viewport.getBoundingClientRect();
        const Wv = Math.max(rect.width, 1);
        const Hv = Math.max(rect.height, 1);
        const Wi = intr.width;
        const Hi = intr.height;

        // P0-2 & P0-4: Exact undistorted pinhole projection matching object-fit: contain
        const aspectV = Wv / Hv;
        const aspectI = Wi / Hi;
        let Wr, Hr, scale;
        if (aspectI <= aspectV) {
            Hr = Hv;
            Wr = Hv * aspectI;
            scale = Hr / Hi;
        } else {
            Wr = Wv;
            Hr = Wv / aspectI;
            scale = Wr / Wi;
        }

        const fx = scale * intr.fx;
        const fy = scale * intr.fy;
        const cx = 0.5 * (Wv - Wr) + scale * intr.cx;
        const cy = 0.5 * (Hv - Hr) + scale * intr.cy;

        const n = this.camera.near;
        const f = this.camera.far;

        // Also update standard fov/aspect metadata for tooling consistency
        this.camera.fov = THREE.MathUtils.radToDeg(2 * Math.atan(Hi / (2 * Math.max(intr.fy, 1))));
        this.camera.aspect = aspectV;

        // Exact OpenCV pinhole matrix (handles fx != fy, off-center cx/cy, and contain letterboxing)
        this.camera.projectionMatrix.set(
            (2 * fx) / Wv, 0, 1 - (2 * cx) / Wv, 0,
            0, (2 * fy) / Hv, (2 * cy) / Hv - 1, 0,
            0, 0, -(f + n) / (f - n), -(2 * f * n) / (f - n),
            0, 0, -1, 0
        );
        this.camera.projectionMatrixInverse.copy(this.camera.projectionMatrix).invert();
    }

    enterStreetView(idx) {
        const cameras = this.currentSceneData?.cameras || [];
        if (idx < 0 || idx >= cameras.length) return;

        this.activeCameraIndex = idx;
        const camData = cameras[idx];
        const center = new THREE.Vector3(...camData.center);
        const { forward, quaternion } = this.getCameraBasis(camData);

        // P0-3: Disable OrbitControls so controls.update() never fights StreetView pose
        this.controls.enabled = false;
        this.controls.target.copy(center).addScaledVector(forward, 1.0);

        // Smooth 550ms ease transition into exact camera center & quaternion
        this.poseAnim = {
            startTime: performance.now(),
            duration: 550,
            startPos: this.camera.position.clone(),
            endPos: center.clone(),
            startQuat: this.camera.quaternion.clone(),
            endQuat: quaternion.clone(),
            camData
        };

        this.isStreetViewActive = true;
        const svUrl = this.assetUrl(camData.undistorted_url || camData.original_url);
        if (svUrl) this.dom.svImage.src = svUrl;
        // Start transparent during fly-in transition, then fade in once snapped to exact pose
        this.dom.svImage.style.opacity = '0';
        this.dom.svCameraLabel.textContent = `StreetView #${idx}: ${camData.name}`;
        this.dom.svOverlay.style.display = 'block';

        // Highlight active frustum & hide frustums/spheres immediately on top of the active camera lens
        this.layers.frustums.children.forEach((f, i) => {
            f.material.color.set(i === idx ? 0xf59e0b : 0x38bdf8);
            f.visible = (i !== idx);
        });
        this.layers.frustumHits.children.forEach((h, i) => {
            h.material.color.set(i === idx ? 0xf59e0b : 0x38bdf8);
            const distToCam = h.position.distanceTo(center);
            h.visible = (i !== idx) && distToCam > 1.8;
        });
        this.dom.filmstrip.querySelectorAll('.filmstrip-item').forEach((el, i) => {
            el.classList.toggle('active', i === idx);
        });
    }

    stepStreetView(delta) {
        const cameras = this.currentSceneData?.cameras || [];
        if (cameras.length === 0) return;
        const nextIdx = (this.activeCameraIndex + delta + cameras.length) % cameras.length;
        this.enterStreetView(nextIdx);
    }

    exitStreetView(immediate = false) {
        const wasActive = this.isStreetViewActive;
        this.isStreetViewActive = false;
        this.activeCameraIndex = -1;
        this.poseAnim = null;

        this.dom.svOverlay.style.display = 'none';
        this.dom.svImage.removeAttribute('src');

        // Restore standard orbit perspective & re-enable OrbitControls
        this.camera.fov = 45;
        const rect = this.dom.viewport.getBoundingClientRect();
        this.camera.aspect = Math.max(rect.width, 1) / Math.max(rect.height, 1);
        this.camera.updateProjectionMatrix();
        this.controls.enabled = true;

        if (wasActive && !immediate) {
            // Pull back slightly along view axis so user can orbit smoothly from last camera
            const back = new THREE.Vector3(0, 0, 1).applyQuaternion(this.camera.quaternion);
            this.camera.position.addScaledVector(back, 3.0);
            this.controls.update();
        }

        this.layers.frustums.children.forEach(f => {
            f.material.color.set(0x38bdf8);
            f.visible = true;
        });
        this.layers.frustumHits.children.forEach(h => {
            h.material.color.set(0x38bdf8);
            h.visible = true;
        });
        this.dom.filmstrip.querySelectorAll('.filmstrip-item').forEach(el => el.classList.remove('active'));
    }

    onCanvasClick(event) {
        const rect = this.renderer.domElement.getBoundingClientRect();
        this.mouse.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
        this.mouse.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;

        this.raycaster.setFromCamera(this.mouse, this.camera);
        const hits = this.raycaster.intersectObjects(this.layers.frustumHits.children, false);
        if (hits.length > 0) {
            const targetIdx = hits[0].object.userData.cameraIndex;
            if (targetIdx !== undefined && targetIdx !== this.activeCameraIndex) {
                this.enterStreetView(targetIdx);
                return;
            }
        }
    }

    switchTab(tabId) {
        this.dom.tabBtns.forEach(b => b.classList.toggle('active', b.dataset.tab === tabId));
        this.dom.tabContents.forEach(c => c.classList.toggle('active', c.id === `tab-${tabId}`));

        if (tabId !== 'world') {
            this.exitStreetView(true);
        } else {
            this.onViewportResize();
        }
    }

    populateSecondaryTabs(data) {
        // Tab 2: Epipolar Geometry (P0-6 URL prefix + P0-7 <img id="epipolar-img">)
        const pairList = document.getElementById('pair-registry-items');
        const epipolarImg = document.getElementById('epipolar-img');
        const epipolarStatus = document.getElementById('epipolar-status');
        pairList.innerHTML = '';

        const pairs = data.epipolar_pairs || [];
        const selectPair = (p, liEl) => {
            pairList.querySelectorAll('li').forEach(el => el.classList.remove('active'));
            if (liEl) liEl.classList.add('active');
            const sampson = Number.isFinite(p.sampson_error) ? p.sampson_error.toFixed(4) : 'N/A';
            const parallax = Number.isFinite(p.median_parallax_deg) ? p.median_parallax_deg.toFixed(1) : 'N/A';
            epipolarStatus.textContent = `${p.name_i} ↔ ${p.name_j} | Inliers: ${p.inliers} | Sampson Error: ${sampson} px | Parallax: ${parallax}°`;
            const url = this.assetUrl(p.viz_file);
            if (url) epipolarImg.src = url;
        };

        pairs.forEach((p, idx) => {
            const li = document.createElement('li');
            li.textContent = `#${idx + 1} ${p.name_i} ↔ ${p.name_j} (${p.inliers} inliers)`;
            li.addEventListener('click', () => selectPair(p, li));
            pairList.appendChild(li);
            if (idx === 0) selectPair(p, li);
        });

        if (pairs.length === 0) {
            epipolarImg.removeAttribute('src');
            epipolarStatus.textContent = 'No epipolar pair visualizations available for this scene.';
        }

        // Tab 3: Distortion Removal Gallery (P0-6 URL prefix)
        const distGallery = document.getElementById('distortion-gallery');
        distGallery.innerHTML = '';
        (data.distortion_comparisons || []).forEach(d => {
            const url = this.assetUrl(d.viz_file);
            if (!url) return;
            const card = document.createElement('div');
            card.className = 'gallery-card';
            const img = document.createElement('img');
            img.src = url;
            img.alt = `Distortion comparison ${d.name}`;
            const cap = document.createElement('div');
            cap.className = 'gallery-caption';
            const k1 = Number.isFinite(d.k1) ? d.k1.toFixed(4) : '0.0000';
            const k2 = Number.isFinite(d.k2) ? d.k2.toFixed(4) : '0.0000';
            cap.textContent = `${d.name} · k1=${k1}, k2=${k2}`;
            card.appendChild(img);
            card.appendChild(cap);
            distGallery.appendChild(card);
        });

        // Tab 3: Orthographic Facades Gallery (P0-6 URL prefix & null guard)
        const facadeGallery = document.getElementById('facade-gallery');
        facadeGallery.innerHTML = '';
        (data.planes || []).forEach(p => {
            const url = this.assetUrl(p.texture_file);
            if (!url) return;
            const card = document.createElement('div');
            card.className = 'gallery-card';
            const img = document.createElement('img');
            img.src = url;
            img.alt = `Orthographic Facade ${p.plane_id}`;
            const cap = document.createElement('div');
            cap.className = 'gallery-caption';
            cap.textContent = `Plane #${p.plane_id} · ${p.inlier_count} 3D inliers · Best Cam #${p.best_camera_id}`;
            card.appendChild(img);
            card.appendChild(cap);
            facadeGallery.appendChild(card);
        });
    }

    disposeGroup(group) {
        while (group.children.length > 0) {
            const obj = group.children[0];
            group.remove(obj);
            if (obj.geometry) obj.geometry.dispose();
            if (obj.material) {
                const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
                mats.forEach(mat => {
                    if (mat.map) mat.map.dispose();
                    mat.dispose();
                });
            }
        }
    }

    clearScene() {
        // P0-9: Full GPU geometry/material/texture disposal and group clearing
        if (this.layers.dense) {
            this.scene.remove(this.layers.dense);
            this.layers.dense.geometry.dispose();
            this.layers.dense.material.dispose();
            this.layers.dense = null;
        }
        if (this.layers.sparse) {
            this.scene.remove(this.layers.sparse);
            this.layers.sparse.geometry.dispose();
            this.layers.sparse.material.dispose();
            this.layers.sparse = null;
        }
        this.disposeGroup(this.layers.facades);
        this.disposeGroup(this.layers.frustums);
        this.disposeGroup(this.layers.frustumHits);
        this.dom.filmstrip.innerHTML = '';
    }

    showLoading(show, text = '') {
        this.dom.loadingText.textContent = text;
        this.dom.loading.style.display = show ? 'flex' : 'none';
    }

    onViewportResize() {
        const rect = this.dom.viewport.getBoundingClientRect();
        const width = Math.max(rect.width, 1);
        const height = Math.max(rect.height, 1);
        this.renderer.setSize(width, height, false);

        if (this.isStreetViewActive && this.activeCameraIndex >= 0) {
            const camData = this.currentSceneData?.cameras?.[this.activeCameraIndex];
            if (camData) {
                this.applyStreetViewProjection(camData);
                return;
            }
        }
        this.camera.aspect = width / height;
        this.camera.updateProjectionMatrix();
    }

    startLoop() {
        const animate = () => {
            requestAnimationFrame(animate);

            if (this.poseAnim) {
                const elapsed = performance.now() - this.poseAnim.startTime;
                const t = Math.min(elapsed / this.poseAnim.duration, 1.0);
                // Smooth cubic ease-out
                const ease = 1 - Math.pow(1 - t, 3);
                this.camera.position.lerpVectors(this.poseAnim.startPos, this.poseAnim.endPos, ease);
                this.camera.quaternion.slerpQuaternions(this.poseAnim.startQuat, this.poseAnim.endQuat, ease);
                this.applyStreetViewProjection(this.poseAnim.camData);
                if (t >= 1.0) {
                    this.poseAnim = null;
                    this.dom.svImage.style.opacity = String(parseFloat(this.dom.controls.svOpacity.value));
                }
            } else if (!this.isStreetViewActive && this.controls.enabled) {
                this.controls.update();
            }

            this.renderer.render(this.scene, this.camera);
        };
        animate();
    }
}

window.addEventListener('DOMContentLoaded', () => {
    window.App = new EpipolarEngine();
});
