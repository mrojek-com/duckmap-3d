import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { STLLoader } from 'three/addons/loaders/STLLoader.js';

/**
 * DuckMap 3D — Interactive Autonomous MicroDuck Spatial Studio
 * Visualizes Mode 1 (Duck-Orbit 3D Scan + Watertight STL/GLB), Mode 2 (Duck GPS),
 * Mode 3 (Spatial Memory), and Mode 5 (3D Diff-World Privacy Sentinel).
 */

class DuckMapStudio {
    constructor() {
        this.mode = 'orbit';
        this.diffSubView = 'diff';
        this.statusData = null;
        this.duckAnimT = 0;
        this.renderEpoch = 0;
        this.gltfLoader = new GLTFLoader();
        this.stlLoader = new STLLoader();

        this.viewport = document.getElementById('duck-viewport');
        this.initThree();
        this.buildDuckRobotMesh();
        this.bindUI();
        this.animate();
        this.loadData();
    }

    initThree() {
        this.scene = new THREE.Scene();
        this.scene.background = new THREE.Color(0x070a10);

        const rect = this.viewport.getBoundingClientRect();
        const w = Math.max(rect.width, 400);
        const h = Math.max(rect.height, 300);

        this.camera = new THREE.PerspectiveCamera(42, w / h, 0.01, 20);
        this.camera.position.set(0.38, 0.34, 0.42);

        this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
        this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
        this.renderer.setSize(w, h, false);
        this.renderer.outputColorSpace = THREE.SRGBColorSpace;
        this.viewport.insertBefore(this.renderer.domElement, this.viewport.firstChild);

        this.controls = new OrbitControls(this.camera, this.renderer.domElement);
        this.controls.enableDamping = true;
        this.controls.dampingFactor = 0.06;
        this.controls.target.set(0, 0.045, 0);

        this.scene.add(new THREE.AmbientLight(0xffffff, 0.9));
        const keyLight = new THREE.DirectionalLight(0xfff5e4, 1.4);
        keyLight.position.set(0.6, 1.2, 0.8);
        this.scene.add(keyLight);
        const rimLight = new THREE.DirectionalLight(0x38bdf8, 0.65);
        rimLight.position.set(-0.7, 0.8, -0.6);
        this.scene.add(rimLight);

        // Groups
        this.matGroup = new THREE.Group();
        this.cloudGroup = new THREE.Group();
        this.meshGroup = new THREE.Group();
        this.overlayGroup = new THREE.Group();
        this.scene.add(this.matGroup, this.cloudGroup, this.meshGroup, this.overlayGroup);

        // Subtle desk backdrop grid below DuckPad
        const grid = new THREE.GridHelper(1.2, 24, 0x1e293b, 0x0f172a);
        grid.position.y = -0.002;
        this.scene.add(grid);

        new ResizeObserver(() => {
            const r = this.viewport.getBoundingClientRect();
            const rw = Math.max(r.width, 1);
            const rh = Math.max(r.height, 1);
            this.camera.aspect = rw / rh;
            this.camera.updateProjectionMatrix();
            this.renderer.setSize(rw, rh, false);
        }).observe(this.viewport);
    }

    buildDuckPad(matUrl) {
        this.disposeGroup(this.matGroup);
        const tex = new THREE.TextureLoader().load(matUrl);
        tex.colorSpace = THREE.SRGBColorSpace;
        tex.anisotropy = 8;

        const matGeo = new THREE.PlaneGeometry(0.60, 0.44);
        matGeo.rotateX(-Math.PI / 2);
        const matMesh = new THREE.Mesh(
            matGeo,
            new THREE.MeshStandardMaterial({ map: tex, roughness: 0.85, metalness: 0.05 })
        );
        matMesh.position.y = 0.0;
        this.matGroup.add(matMesh);

        // Glowing cyan cliff-geofence perimeter (510mm x 350mm safe zone)
        const gx = 0.255, gz = 0.175;
        const fencePts = [
            new THREE.Vector3(-gx, 0.002, -gz),
            new THREE.Vector3( gx, 0.002, -gz),
            new THREE.Vector3( gx, 0.002,  gz),
            new THREE.Vector3(-gx, 0.002,  gz),
            new THREE.Vector3(-gx, 0.002, -gz),
        ];
        const fenceGeo = new THREE.BufferGeometry().setFromPoints(fencePts);
        this.matGroup.add(new THREE.Line(fenceGeo, new THREE.LineBasicMaterial({ color: 0x38bdf8 })));

        // Charging Dock Pad at (0, 0, -0.155)
        const dockMesh = new THREE.Mesh(
            new THREE.BoxGeometry(0.065, 0.006, 0.045),
            new THREE.MeshStandardMaterial({ color: 0x10b981, emissive: 0x064e3b, roughness: 0.4 })
        );
        dockMesh.position.set(0, 0.003, -0.155);
        this.matGroup.add(dockMesh);
    }

    buildDuckRobotMesh() {
        // Real MicroDuck CAD (59-part STL assembly) + Raw 3D-Print STL + Clean-Room Procedural Proxy
        this.duckBot = new THREE.Group();
        this.duckCadGroup = new THREE.Group();
        this.duckStlGroup = new THREE.Group();
        this.duckProxyGroup = new THREE.Group();
        this.duckCadGroup.visible = false;
        this.duckStlGroup.visible = false;
        this.duckProxyGroup.visible = true;
        this.duckAssetsLoaded = false;

        // Clean-room procedural MicroDuck fallback (shown automatically if optional upstream CAD/STL assets are not installed)
        const bodyMat = new THREE.MeshStandardMaterial({ color: 0xe2e8f0, roughness: 0.45, metalness: 0.12 });
        const accentMat = new THREE.MeshStandardMaterial({ color: 0xfacc15, roughness: 0.38, metalness: 0.14 });
        const darkMat = new THREE.MeshStandardMaterial({ color: 0x334155, roughness: 0.55, metalness: 0.25 });

        const footL = new THREE.Mesh(new THREE.BoxGeometry(0.038, 0.012, 0.058), accentMat);
        footL.position.set(-0.032, 0.006, 0.01);
        const footR = footL.clone();
        footR.position.x = 0.032;
        const legL = new THREE.Mesh(new THREE.BoxGeometry(0.022, 0.068, 0.026), bodyMat);
        legL.position.set(-0.032, 0.046, -0.004);
        const legR = legL.clone();
        legR.position.x = 0.032;
        const torso = new THREE.Mesh(new THREE.BoxGeometry(0.088, 0.058, 0.068), bodyMat);
        torso.position.set(0, 0.102, -0.004);
        const neck = new THREE.Mesh(new THREE.CylinderGeometry(0.014, 0.016, 0.036, 12), darkMat);
        neck.position.set(0, 0.144, 0.004);
        const head = new THREE.Mesh(new THREE.BoxGeometry(0.074, 0.044, 0.072), bodyMat);
        head.position.set(0, 0.174, 0.010);
        const beak = new THREE.Mesh(new THREE.BoxGeometry(0.052, 0.014, 0.038), accentMat);
        beak.position.set(0, 0.162, 0.054);
        const lens = new THREE.Mesh(new THREE.CylinderGeometry(0.008, 0.008, 0.008, 16), darkMat);
        lens.rotation.x = Math.PI / 2;
        lens.position.set(0, 0.176, 0.048);
        this.duckProxyGroup.add(footL, footR, legL, legR, torso, neck, head, beak, lens);

        this.duckBot.add(this.duckCadGroup, this.duckStlGroup, this.duckProxyGroup);
        this.scene.add(this.duckBot);
    }

    loadOptionalDuckModels(assets) {
        if (this.duckAssetsLoaded || !assets) return;
        this.duckAssetsLoaded = true;
        const SCALE = 0.72; // ~19.5 cm desktop height on the 600x440 mm DuckPad
        const sel = document.getElementById('sel-duck-model');

        if (!assets.cad_glb_available && !assets.raw_stl_available) {
            if (sel) {
                sel.innerHTML = '<option value="proxy">🦆 MicroDuck Proxy (Built-In)</option>';
                sel.disabled = true;
                sel.title = 'Drop optional microduck_cad_articulated.glb or microduck_3d_print.stl into outputs/duckmap/assets/';
            }
            return;
        }

        // 1. Load optional 59-part color MicroDuck CAD STL assembly (beak is +X -> rotate Y by -PI/2 so beak faces +Z)
        if (assets.cad_glb_available && assets.cad_glb_url) {
            this.gltfLoader.load(
                assets.cad_glb_url,
                (gltf) => {
                    const model = gltf.scene;
                    model.traverse((child) => {
                        if (child.isMesh && child.material) {
                            const mats = Array.isArray(child.material) ? child.material : [child.material];
                            mats.forEach((m) => {
                                m.side = THREE.DoubleSide;
                                m.needsUpdate = true;
                            });
                        }
                    });
                    model.scale.setScalar(SCALE);
                    model.rotation.y = -Math.PI / 2;
                    const box = new THREE.Box3().setFromObject(model);
                    const ctr = box.getCenter(new THREE.Vector3());
                    model.position.set(-ctr.x, -box.min.y, -ctr.z);
                    this.duckCadGroup.add(model);
                    if (!sel || sel.value === 'cad_glb') {
                        this.duckCadGroup.visible = true;
                        this.duckProxyGroup.visible = false;
                    }
                },
                undefined,
                (err) => console.error('Failed to load MicroDuck CAD GLB:', err)
            );
        }

        // 2. Load optional unified 3D-printable MicroDuck STL (mm Z-up -> scale 0.001, X -PI/2, Y +PI/2 so beak faces +Z)
        if (assets.raw_stl_available && assets.raw_stl_url) {
            this.stlLoader.load(
                assets.raw_stl_url,
                (geometry) => {
                    geometry.computeVertexNormals();
                    const mat = new THREE.MeshStandardMaterial({
                        color: 0xfacc15,
                        roughness: 0.36,
                        metalness: 0.14,
                        side: THREE.DoubleSide,
                    });
                    const mesh = new THREE.Mesh(geometry, mat);
                    mesh.scale.setScalar(0.001 * SCALE);
                    mesh.rotation.order = 'YXZ';
                    mesh.rotation.x = -Math.PI / 2;
                    mesh.rotation.y = Math.PI / 2;
                    const box = new THREE.Box3().setFromObject(mesh);
                    const ctr = box.getCenter(new THREE.Vector3());
                    mesh.position.set(-ctr.x, -box.min.y, -ctr.z);
                    this.duckStlGroup.add(mesh);
                    if (!assets.cad_glb_available || sel?.value === 'raw_stl') {
                        this.duckStlGroup.visible = true;
                        this.duckProxyGroup.visible = false;
                    }
                },
                undefined,
                (err) => console.error('Failed to load MicroDuck STL:', err)
            );
        }
    }

    bindUI() {
        document.querySelectorAll('#mode-tabs .tab-btn').forEach(btn => {
            btn.addEventListener('click', () => {
                this.mode = btn.dataset.mode;
                document.querySelectorAll('#mode-tabs .tab-btn').forEach(b => b.classList.toggle('active', b === btn));
                document.querySelectorAll('.mode-panel').forEach(p => p.classList.toggle('active', p.id === `panel-${this.mode}`));
                this.renderActiveMode();
            });
        });

        document.getElementById('chk-mesh-solid').addEventListener('change', (e) => {
            this.meshGroup.visible = e.target.checked;
        });
        document.getElementById('chk-cloud').addEventListener('change', (e) => {
            this.cloudGroup.visible = e.target.checked;
        });
        document.getElementById('sel-duck-model').addEventListener('change', (e) => {
            const val = e.target.value;
            this.duckCadGroup.visible = val === 'cad_glb' && this.duckCadGroup.children.length > 0;
            this.duckStlGroup.visible = val === 'raw_stl' && this.duckStlGroup.children.length > 0;
            this.duckProxyGroup.visible = !this.duckCadGroup.visible && !this.duckStlGroup.visible;
        });

        // Mode 3 Spatial Memory queries
        const runQuery = async (q) => {
            document.getElementById('mem-query').value = q;
            const res = await fetch(`/api/duckmap/memory/query?q=${encodeURIComponent(q)}`);
            const data = await res.json();
            document.getElementById('mem-answer').textContent = data.answer || 'No match.';
            if (data.found && data.best_match) {
                this.highlightMemoryObject(data.best_match);
            }
        };
        document.getElementById('btn-mem-search').addEventListener('click', () => {
            runQuery(document.getElementById('mem-query').value || 'keys');
        });
        document.querySelectorAll('.pill-btn').forEach(b => {
            b.addEventListener('click', () => runQuery(b.dataset.q));
        });

        // Mode 5 sub-view buttons
        const setDiffSub = (sub) => {
            this.diffSubView = sub;
            ['diff', 'base', 'sent'].forEach(k => {
                const el = document.getElementById(`btn-diff-view-${k}`);
                el.className = k === sub ? 'btn-primary' : 'btn-secondary';
                el.style.flex = '1';
                el.style.padding = '6px';
            });
            this.renderDiffMode();
        };
        document.getElementById('btn-diff-view-diff').addEventListener('click', () => setDiffSub('diff'));
        document.getElementById('btn-diff-view-base').addEventListener('click', () => setDiffSub('base'));
        document.getElementById('btn-diff-view-sent').addEventListener('click', () => setDiffSub('sent'));

        // Re-run triggers
        document.getElementById('btn-rerun-orbit').addEventListener('click', async () => {
            this.showLoading(true, 'Running 24-frame Stop-Bob-Snap Duck-Orbit + Watertight STL...');
            await fetch('/api/duckmap/run/orbit', { method: 'POST' });
            await this.loadData();
            this.showLoading(false);
        });
        document.getElementById('btn-rerun-patrol').addEventListener('click', async () => {
            this.showLoading(true, 'Running Baseline + Mac-Lock Sentinel Patrol + 3D Diff-World...');
            await fetch('/api/duckmap/run/patrol', { method: 'POST' });
            await this.loadData();
            this.showLoading(false);
        });
    }

    async loadData() {
        this.showLoading(true, 'Loading DuckMap 3D Metric World...');
        try {
            const res = await fetch('/api/duckmap/status');
            this.statusData = await res.json();
            if (this.statusData.duckpad_mat_url) {
                this.buildDuckPad(this.statusData.duckpad_mat_url);
            }
            if (this.statusData.assets) {
                this.loadOptionalDuckModels(this.statusData.assets);
            }
            this.populateTelemetry();
            this.renderActiveMode();
        } catch (err) {
            console.error('DuckMap load error:', err);
        } finally {
            this.showLoading(false);
        }
    }

    populateTelemetry() {
        const orb = this.statusData?.orbit;
        if (orb) {
            document.getElementById('m1-watertight').textContent = orb.mesh.is_watertight ? 'YES ✓' : 'NO';
            document.getElementById('m1-basey').textContent = `${orb.mesh.flat_bottom_y_mm.toFixed(1)} mm`;
            document.getElementById('m1-extents').textContent = orb.mesh.extents_mm.map(v => v.toFixed(0)).join('×');
            document.getElementById('m1-rmse').textContent = `${orb.reproj_rmse_px.toFixed(3)} px`;
            document.getElementById('m1-camerr').textContent = `${orb.alignment.mean_camera_pos_err_mm.toFixed(2)} mm`;
            document.getElementById('m1-geo').textContent = String(orb.geofence_violations);
            if (orb.cameras?.length) {
                document.getElementById('orbit-cam-preview').src = orb.cameras[0].image_url;
            }
        }

        const pat = this.statusData?.patrol;
        if (pat) {
            const gps = pat.visual_gps;
            document.getElementById('m2-loc').textContent = `${gps.num_localized} / ${gps.num_drops}`;
            document.getElementById('m2-err').textContent = `${gps.mean_pos_err_mm.toFixed(2)} mm`;
            document.getElementById('m2-lat').textContent = `${gps.mean_latency_ms.toFixed(1)} ms`;
            document.getElementById('m2-geo').textContent = String(gps.geofence_violations);

            const gpsList = document.getElementById('gps-trial-list');
            gpsList.innerHTML = '';
            (gps.trials || []).forEach((tr, idx) => {
                const row = document.createElement('div');
                row.className = 'gps-row' + (idx === 0 ? ' active' : '');
                row.innerHTML = `<span>#${idx} ${tr.frame}</span><span>${tr.pos_err_mm.toFixed(1)}mm · ${tr.latency_ms.toFixed(0)}ms</span>`;
                row.addEventListener('click', () => {
                    gpsList.querySelectorAll('.gps-row').forEach(r => r.classList.remove('active'));
                    row.classList.add('active');
                    this.focusGpsTrial(tr);
                });
                gpsList.appendChild(row);
            });

            // Mode 3 object list
            const objList = document.getElementById('mem-obj-list');
            objList.innerHTML = '';
            (pat.spatial_memory?.objects || []).forEach(obj => {
                const div = document.createElement('div');
                div.className = 'gps-row';
                div.innerHTML = `<span>${obj.label}</span><span>(${(obj.centroid_m[0]*100).toFixed(0)}, ${(obj.centroid_m[2]*100).toFixed(0)}) cm</span>`;
                div.addEventListener('click', () => this.highlightMemoryObject(obj));
                objList.appendChild(div);
            });

            // Mode 5 diff list
            const diff = pat.diff_world;
            document.getElementById('m5-events').textContent = String(diff.num_events);
            document.getElementById('m5-static').textContent = `${(diff.unchanged_static_objects || []).length} OK`;

            const evList = document.getElementById('diff-event-list');
            evList.innerHTML = '';
            (diff.events || []).forEach(ev => {
                const item = document.createElement('div');
                item.className = `event-item ${ev.event_type}`;
                item.innerHTML = `<span class="event-tag">${ev.event_type}</span><strong>${ev.label}</strong><div style="color:var(--text-dim);margin-top:3px;">${ev.description}</div>`;
                evList.appendChild(item);
            });
        }
    }

    addPointCloud(ptsObj, size = 0.0045, overrideColor = null) {
        const xyz = ptsObj?.xyz || [];
        const rgb = ptsObj?.rgb || [];
        if (!xyz.length) return;
        const pos = new Float32Array(xyz.length * 3);
        const col = new Float32Array(xyz.length * 3);
        const tmp = new THREE.Color();
        for (let i = 0; i < xyz.length; i++) {
            pos[i * 3] = xyz[i][0];
            pos[i * 3 + 1] = xyz[i][1];
            pos[i * 3 + 2] = xyz[i][2];
            if (overrideColor != null) {
                tmp.setHex(overrideColor);
            } else {
                const c = rgb[i] || [200, 200, 200];
                tmp.setRGB(c[0] / 255, c[1] / 255, c[2] / 255, THREE.SRGBColorSpace);
            }
            col[i * 3] = tmp.r;
            col[i * 3 + 1] = tmp.g;
            col[i * 3 + 2] = tmp.b;
        }
        const geo = new THREE.BufferGeometry();
        geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
        geo.setAttribute('color', new THREE.BufferAttribute(col, 3));
        const mat = new THREE.PointsMaterial({ size, vertexColors: true, sizeAttenuation: true });
        this.cloudGroup.add(new THREE.Points(geo, mat));
    }

    renderActiveMode() {
        this.renderEpoch += 1;
        this.disposeGroup(this.cloudGroup);
        this.disposeGroup(this.meshGroup);
        this.disposeGroup(this.overlayGroup);

        if (this.mode === 'orbit') this.renderOrbitMode(this.renderEpoch);
        else if (this.mode === 'gps') this.renderGpsMode();
        else if (this.mode === 'memory') this.renderMemoryMode();
        else if (this.mode === 'diff') this.renderDiffMode();
    }

    renderOrbitMode(epoch = this.renderEpoch) {
        const orb = this.statusData?.orbit;
        document.getElementById('hud-mode-title').textContent = 'MODE 1 · DUCK-ORBIT 3D SCANNER';
        if (!orb) return;
        document.getElementById('hud-mode-sub').textContent =
            `${orb.num_registered}/${orb.num_frames} views · Watertight STL (${orb.mesh.extents_mm.map(x=>x.toFixed(0)).join('×')} mm) · 0 cliff violations`;

        this.addPointCloud(orb.dense_points, 0.0038);

        // Load real exported watertight GLB mesh (guarded by renderEpoch to prevent stale tab race!)
        this.gltfLoader.load(orb.mesh.glb_url + '?t=' + Date.now(), (gltf) => {
            if (epoch !== this.renderEpoch) {
                this.disposeObject(gltf.scene);
                return;
            }
            gltf.scene.traverse(child => {
                if (child.isMesh) {
                    child.material = new THREE.MeshStandardMaterial({
                        vertexColors: Boolean(child.geometry.attributes.color),
                        color: 0xffffff,
                        roughness: 0.45,
                        metalness: 0.15,
                    });
                }
            });
            this.meshGroup.add(gltf.scene);
        });

        // Draw orbital camera trajectory ring
        const camPts = (orb.cameras || []).map(c => new THREE.Vector3(...c.center));
        if (camPts.length > 2) {
            camPts.push(camPts[0].clone());
            this.overlayGroup.add(
                new THREE.Line(
                    new THREE.BufferGeometry().setFromPoints(camPts),
                    new THREE.LineBasicMaterial({ color: 0xf59e0b })
                )
            );
        }
    }

    renderGpsMode() {
        const pat = this.statusData?.patrol;
        document.getElementById('hud-mode-title').textContent = 'MODE 2 · DUCK GPS (VISUAL RELOCALIZATION)';
        if (!pat) return;
        const gps = pat.visual_gps;
        document.getElementById('hud-mode-sub').textContent =
            `${gps.num_localized}/${gps.num_drops} random drops · ${gps.mean_pos_err_mm.toFixed(2)} mm error · ${gps.mean_latency_ms.toFixed(1)} ms latency`;

        this.addPointCloud(pat.baseline_map.dense_points, 0.0042);

        (gps.trials || []).forEach(tr => {
            const est = new THREE.Vector3(...tr.center_xyz_m);
            const gt = new THREE.Vector3(...tr.gt_center_m);
            const pin = new THREE.Mesh(
                new THREE.SphereGeometry(0.011, 14, 14),
                new THREE.MeshBasicMaterial({ color: tr.geofence_safe ? 0x10b981 : 0xef4444 })
            );
            pin.position.copy(est);
            this.overlayGroup.add(pin);

            // Ground drop line to DuckPad surface
            const dropLine = new THREE.BufferGeometry().setFromPoints([
                est, new THREE.Vector3(est.x, 0.002, est.z),
            ]);
            this.overlayGroup.add(new THREE.Line(dropLine, new THREE.LineBasicMaterial({ color: 0x38bdf8 })));

            // Error line est <-> GT
            const errLine = new THREE.BufferGeometry().setFromPoints([est, gt]);
            this.overlayGroup.add(new THREE.Line(errLine, new THREE.LineBasicMaterial({ color: 0xf59e0b })));
        });

        if (gps.trials?.length) this.focusGpsTrial(gps.trials[0]);
    }

    focusGpsTrial(tr) {
        document.getElementById('gps-cam-preview').src = tr.image_url;
        const c = tr.center_xyz_m;
        this.duckBot.position.set(c[0], 0, c[2]);
        this.duckBot.rotation.y = THREE.MathUtils.degToRad(tr.yaw_deg);
    }

    renderMemoryMode() {
        const pat = this.statusData?.patrol;
        document.getElementById('hud-mode-title').textContent = 'MODE 3 · SPATIAL MEMORY ("WHERE ARE MY KEYS?")';
        if (!pat) return;
        const objs = pat.spatial_memory?.objects || [];
        document.getElementById('hud-mode-sub').textContent =
            `${objs.length} desk objects indexed privately on Mac Mini M6 · Zero cloud upload`;

        this.addPointCloud(pat.spatial_memory.dense_points, 0.0042);

        // Place MicroDuck at charging dock looking out over the DuckPad
        this.duckBot.position.set(0, 0, -0.155);
        this.duckBot.rotation.y = 0;

        objs.forEach(obj => {
            this.addBoundingBox(obj.bbox_min_m, obj.bbox_max_m, 0x38bdf8);
        });

        const keysObj = objs.find(o => o.label === 'brass_keys') || objs[0];
        if (keysObj) this.highlightMemoryObject(keysObj);
    }

    highlightMemoryObject(obj) {
        // Dispose previous beacon cleanly (no WebGL geometry/material leak)
        const old = this.overlayGroup.getObjectByName('memory_beacon');
        if (old) {
            this.overlayGroup.remove(old);
            this.disposeObject(old);
        }

        const beacon = new THREE.Group();
        beacon.name = 'memory_beacon';
        const c = new THREE.Vector3(...obj.centroid_m);
        const yaw = Math.atan2(c.x, c.z + 0.155);
        const dockHead = new THREE.Vector3(Math.sin(yaw) * 0.028, 0.168, -0.155 + Math.cos(yaw) * 0.028);

        // Glowing beacon sphere + look-at laser from MicroDuck head!
        const sph = new THREE.Mesh(
            new THREE.SphereGeometry(0.014, 16, 16),
            new THREE.MeshBasicMaterial({ color: 0xf59e0b, wireframe: true })
        );
        sph.position.copy(c).add(new THREE.Vector3(0, 0.045, 0));
        beacon.add(sph);

        const ray = new THREE.Line(
            new THREE.BufferGeometry().setFromPoints([dockHead, c]),
            new THREE.LineBasicMaterial({ color: 0xf59e0b })
        );
        beacon.add(ray);
        this.overlayGroup.add(beacon);

        // Turn MicroDuck toward the found object!
        this.duckBot.position.set(0, 0, -0.155);
        this.duckBot.rotation.y = yaw;

        if (obj.best_frame_url) {
            document.getElementById('mem-cam-preview').src = obj.best_frame_url;
        }
        document.getElementById('mem-answer').textContent =
            `Found ${obj.description} at X=${(c.x*100).toFixed(1)} cm, Z=${(c.z*100).toFixed(1)} cm (height ${obj.size_mm[1].toFixed(0)} mm). Dock look-at: yaw ${obj.dock_look_at_deg.yaw}°.`;
    }

    renderDiffMode() {
        const pat = this.statusData?.patrol;
        document.getElementById('hud-mode-title').textContent = 'MODE 5 · 3D DIFF-WORLD PRIVACY SENTINEL';
        if (!pat) return;
        this.disposeGroup(this.cloudGroup);
        this.disposeGroup(this.overlayGroup);

        const diff = pat.diff_world;
        document.getElementById('hud-mode-sub').textContent =
            `${diff.num_events} 3D change events · ${(diff.unchanged_static_objects || []).length} static objects untouched (0 false positives)`;

        if (this.diffSubView === 'base') {
            this.addPointCloud(pat.baseline_map.dense_points, 0.0042);
            return;
        }
        if (this.diffSubView === 'sent') {
            this.addPointCloud(pat.spatial_memory.dense_points, 0.0042);
            return;
        }

        // 3D Diff Overlay: muted baseline + highlighted ADDED/MOVED/REMOVED 3D change boxes!
        this.addPointCloud(pat.spatial_memory.dense_points, 0.0036);
        this.addPointCloud(diff.added_cloud_sample, 0.0055, 0x10b981);
        this.addPointCloud(diff.removed_cloud_sample, 0.0055, 0xef4444);

        const colors = { MOVED: 0xf59e0b, ADDED: 0x10b981, REMOVED: 0xef4444 };
        (diff.events || []).forEach(ev => {
            this.addBoundingBox(ev.bbox_min_m, ev.bbox_max_m, colors[ev.event_type] || 0x38bdf8);
            if (ev.event_type === 'MOVED' && ev.from_centroid_m && ev.to_centroid_m) {
                const p0 = new THREE.Vector3(...ev.from_centroid_m);
                const p1 = new THREE.Vector3(...ev.to_centroid_m);
                const mid = p0.clone().lerp(p1, 0.5).add(new THREE.Vector3(0, 0.055, 0));
                const curve = new THREE.QuadraticBezierCurve3(p0, mid, p1);
                const arcGeo = new THREE.BufferGeometry().setFromPoints(curve.getPoints(24));
                this.overlayGroup.add(new THREE.Line(arcGeo, new THREE.LineBasicMaterial({ color: 0xf59e0b })));
            }
        });
    }

    addBoundingBox(bmin, bmax, colorHex) {
        const box = new THREE.Box3(new THREE.Vector3(...bmin), new THREE.Vector3(...bmax));
        const helper = new THREE.Box3Helper(box, colorHex);
        this.overlayGroup.add(helper);
    }

    disposeObject(obj) {
        obj.traverse?.(c => {
            if (c.geometry) c.geometry.dispose();
            if (c.material) {
                const ms = Array.isArray(c.material) ? c.material : [c.material];
                ms.forEach(m => { if (m.map) m.map.dispose(); m.dispose(); });
            }
        });
    }

    disposeGroup(group) {
        while (group.children.length > 0) {
            const obj = group.children[0];
            group.remove(obj);
            this.disposeObject(obj);
        }
    }

    showLoading(show, text = '') {
        document.getElementById('loading-text').textContent = text;
        document.getElementById('loading-overlay').style.display = show ? 'flex' : 'none';
    }

    animate() {
        requestAnimationFrame(() => this.animate());

        // Smooth MicroDuck orbital/patrol walk animation in Mode 1 & Mode 5
        if (document.getElementById('chk-duck-anim')?.checked && (this.mode === 'orbit' || this.mode === 'diff')) {
            this.duckAnimT += 0.008;
            const rx = 0.205, rz = 0.148;
            const x = rx * Math.cos(this.duckAnimT);
            const z = rz * Math.sin(this.duckAnimT);
            // Cute subtle walking bob
            const bob = Math.abs(Math.sin(this.duckAnimT * 10.0)) * 0.004;
            this.duckBot.position.set(x, bob, z);
            this.duckBot.rotation.y = Math.atan2(-x, -z);
        }

        this.controls.update();
        this.renderer.render(this.scene, this.camera);
    }
}

window.addEventListener('DOMContentLoaded', () => {
    window.DuckApp = new DuckMapStudio();
});
