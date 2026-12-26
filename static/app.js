import * as THREE from "three";

const reducedMotionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");
let prefersReducedMotion = reducedMotionQuery.matches;

// DOM references
const bgCanvas = document.getElementById("bg-canvas");
const pulseIndicator = document.getElementById("pulse-indicator");
const chunksCountEl = document.getElementById("chunks-count");
const ttftValueEl = document.getElementById("ttft-value");
const syncBtn = document.getElementById("sync-btn");
const syncBanner = document.getElementById("sync-banner");
const repoFilterEl = document.getElementById("repo-filter");
const askForm = document.getElementById("ask-form");
const questionInput = document.getElementById("question-input");
const askBtn = document.getElementById("ask-btn");
const streamStatusEl = document.getElementById("stream-status");
const answerMetaEl = document.getElementById("answer-meta");
const citationsSection = document.getElementById("citations-section");
const citationsContainer = document.getElementById("citations-container");
const answerOutput = document.getElementById("answer-output");
const pdfDropzone = document.getElementById("pdf-dropzone");
const pdfFileInput = document.getElementById("pdf-file-input");
const pdfDropzoneText = document.getElementById("pdf-dropzone-text");
const uploadPdfBtn = document.getElementById("upload-pdf-btn");

let isSyncing = false;
let isStreaming = false;
let isUploading = false;
let activeController = null;
let activeCitationUrlMap = new Map();

function updatePulseIndicator() {
  const active = isSyncing || isStreaming || isUploading;
  pulseIndicator.classList.toggle("is-pulsing", active);
}

// ============================================================================
// Three.js WebGL 3D Data-Flow Particle Wave + Connecting Vector Lines
// ============================================================================
function initThreeBackground() {
  if (!bgCanvas) return;

  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({
      canvas: bgCanvas,
      antialias: true,
      alpha: true,
      powerPreference: "high-performance",
    });
  } catch (err) {
    console.warn("WebGL unavailable:", err);
    return;
  }

  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(window.innerWidth, window.innerHeight);

  const scene = new THREE.Scene();
  scene.fog = new THREE.FogExp2(0x060a08, 0.016);

  const camera = new THREE.PerspectiveCamera(
    56,
    window.innerWidth / window.innerHeight,
    0.1,
    180
  );
  camera.position.set(0, 4.5, 34);

  // Soft glowing particle sprite texture
  const spriteCanvas = document.createElement("canvas");
  spriteCanvas.width = 64;
  spriteCanvas.height = 64;
  const ctx = spriteCanvas.getContext("2d");
  const grad = ctx.createRadialGradient(32, 32, 0, 32, 32, 32);
  grad.addColorStop(0, "rgba(255, 255, 255, 1)");
  grad.addColorStop(0.28, "rgba(255, 255, 255, 0.78)");
  grad.addColorStop(0.65, "rgba(255, 255, 255, 0.18)");
  grad.addColorStop(1, "rgba(255, 255, 255, 0)");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 64, 64);
  const particleTexture = new THREE.CanvasTexture(spriteCanvas);

  // Particle wave configuration
  const PARTICLE_COUNT = 780;
  const positions = new Float32Array(PARTICLE_COUNT * 3);
  const colors = new Float32Array(PARTICLE_COUNT * 3);
  const baseY = new Float32Array(PARTICLE_COUNT);
  const baseZ = new Float32Array(PARTICLE_COUNT);
  const speeds = new Float32Array(PARTICLE_COUNT);
  const phases = new Float32Array(PARTICLE_COUNT);
  const lanes = new Float32Array(PARTICLE_COUNT);

  const emeraldColor = new THREE.Color(0x10b981);
  const goldColor = new THREE.Color(0xf59e0b);
  const tempColor = new THREE.Color();

  for (let i = 0; i < PARTICLE_COUNT; i++) {
    const lane = i % 3;
    lanes[i] = lane;
    const x = (Math.random() - 0.5) * 84;
    const z = (Math.random() - 0.5) * 38 - 6;
    const y = (lane - 1) * 4.2 + (Math.random() - 0.5) * 3.8;

    positions[i * 3] = x;
    positions[i * 3 + 1] = y;
    positions[i * 3 + 2] = z;

    baseY[i] = y;
    baseZ[i] = z;
    speeds[i] = 0.03 + Math.random() * 0.055;
    phases[i] = Math.random() * Math.PI * 2;

    const blend = Math.min(1, Math.max(0, (i / PARTICLE_COUNT) * 0.65 + Math.random() * 0.35));
    tempColor.copy(emeraldColor).lerp(goldColor, blend);
    colors[i * 3] = tempColor.r;
    colors[i * 3 + 1] = tempColor.g;
    colors[i * 3 + 2] = tempColor.b;
  }

  const particleGeo = new THREE.BufferGeometry();
  particleGeo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  particleGeo.setAttribute("color", new THREE.BufferAttribute(colors, 3));

  const particleMat = new THREE.PointsMaterial({
    size: 0.72,
    map: particleTexture,
    vertexColors: true,
    transparent: true,
    opacity: 0.88,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
  });

  const particles = new THREE.Points(particleGeo, particleMat);
  scene.add(particles);

  // Connecting lines between a subset of hub particles to represent vector-space clustering
  const HUB_COUNT = 96;
  const MAX_SEGMENTS = 260;
  const linePositions = new Float32Array(MAX_SEGMENTS * 2 * 3);
  const lineColors = new Float32Array(MAX_SEGMENTS * 2 * 3);

  const lineGeo = new THREE.BufferGeometry();
  lineGeo.setAttribute("position", new THREE.BufferAttribute(linePositions, 3));
  lineGeo.setAttribute("color", new THREE.BufferAttribute(lineColors, 3));
  lineGeo.setDrawRange(0, 0);

  const lineMat = new THREE.LineBasicMaterial({
    vertexColors: true,
    transparent: true,
    opacity: 0.24,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
  });

  const linesMesh = new THREE.LineSegments(lineGeo, lineMat);
  scene.add(linesMesh);

  // Mouse parallax tracking
  let mouseX = 0;
  let mouseY = 0;
  let currentCamX = 0;
  let currentCamY = 4.5;
  let currentSpeed = 1.0;
  let simTime = 0;
  let animFrameId = null;

  window.addEventListener(
    "pointermove",
    (e) => {
      if (prefersReducedMotion) return;
      mouseX = (e.clientX / window.innerWidth) * 2 - 1;
      mouseY = (e.clientY / window.innerHeight) * 2 - 1;
    },
    { passive: true }
  );

  function updateConnections(boostFactor) {
    let segIdx = 0;
    const maxDistSq = (7.2 + boostFactor * 0.45) ** 2;

    for (let i = 0; i < HUB_COUNT && segIdx < MAX_SEGMENTS; i++) {
      const i3 = i * 3;
      const ax = positions[i3];
      const ay = positions[i3 + 1];
      const az = positions[i3 + 2];

      for (let j = i + 1; j < HUB_COUNT && segIdx < MAX_SEGMENTS; j++) {
        const j3 = j * 3;
        const dx = ax - positions[j3];
        const dy = ay - positions[j3 + 1];
        const dz = az - positions[j3 + 2];
        const distSq = dx * dx + dy * dy + dz * dz;

        if (distSq < maxDistSq) {
          const out = segIdx * 6;
          linePositions[out] = ax;
          linePositions[out + 1] = ay;
          linePositions[out + 2] = az;
          linePositions[out + 3] = positions[j3];
          linePositions[out + 4] = positions[j3 + 1];
          linePositions[out + 5] = positions[j3 + 2];

          const fade = 1 - Math.sqrt(distSq) / Math.sqrt(maxDistSq);
          lineColors[out] = colors[i3] * fade;
          lineColors[out + 1] = colors[i3 + 1] * fade;
          lineColors[out + 2] = colors[i3 + 2] * fade;
          lineColors[out + 3] = colors[j3] * fade;
          lineColors[out + 4] = colors[j3 + 1] * fade;
          lineColors[out + 5] = colors[j3 + 2] * fade;

          segIdx++;
        }
      }
    }

    lineGeo.setDrawRange(0, segIdx * 2);
    lineGeo.attributes.position.needsUpdate = true;
    lineGeo.attributes.color.needsUpdate = true;
  }

  function stepScene(deltaScale = 1) {
    const targetSpeed = isSyncing || isStreaming ? 4.4 : 1.0;
    currentSpeed += (targetSpeed - currentSpeed) * 0.055;
    simTime += 0.016 * currentSpeed * deltaScale;

    const pulseNormalized = Math.max(0, (currentSpeed - 1.0) / 3.4);
    particleMat.size = 0.72 + pulseNormalized * 0.24;
    lineMat.opacity = 0.22 + pulseNormalized * 0.2;

    for (let i = 0; i < PARTICLE_COUNT; i++) {
      const i3 = i * 3;
      let x = positions[i3] + speeds[i] * currentSpeed * deltaScale;
      if (x > 42) {
        x = -42;
      }
      positions[i3] = x;

      const wave =
        Math.sin(x * 0.14 + simTime * 1.15 + phases[i]) * (1.8 + pulseNormalized * 0.9) +
        Math.cos(baseZ[i] * 0.18 + simTime * 0.8) * 0.9;
      positions[i3 + 1] = baseY[i] + wave;
    }

    particleGeo.attributes.position.needsUpdate = true;
    updateConnections(pulseNormalized);

    // Gentle mouse-responsive parallax camera tilt
    const targetCamX = mouseX * 3.4;
    const targetCamY = 4.5 - mouseY * 2.2;
    currentCamX += (targetCamX - currentCamX) * 0.05;
    currentCamY += (targetCamY - currentCamY) * 0.05;

    camera.position.x = currentCamX;
    camera.position.y = currentCamY;
    camera.lookAt(mouseX * 0.8, -mouseY * 0.5, -4);
    camera.rotation.z = -mouseX * 0.025;

    renderer.render(scene, camera);
  }

  function animate() {
    if (prefersReducedMotion) {
      animFrameId = null;
      return;
    }
    stepScene(1);
    animFrameId = requestAnimationFrame(animate);
  }

  // Initial draw (works for both normal and reduced-motion modes)
  updateConnections(0);
  renderer.render(scene, camera);

  if (!prefersReducedMotion) {
    animFrameId = requestAnimationFrame(animate);
  }

  window.addEventListener("resize", () => {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(window.innerWidth, window.innerHeight);
    if (prefersReducedMotion) {
      renderer.render(scene, camera);
    }
  });

  reducedMotionQuery.addEventListener("change", (event) => {
    prefersReducedMotion = event.matches;
    if (prefersReducedMotion) {
      if (animFrameId !== null) {
        cancelAnimationFrame(animFrameId);
        animFrameId = null;
      }
      camera.position.set(0, 4.5, 34);
      camera.lookAt(0, 0, -4);
      camera.rotation.z = 0;
      renderer.render(scene, camera);
    } else if (animFrameId === null) {
      animFrameId = requestAnimationFrame(animate);
    }
  });
}

// ============================================================================
// Subtle 3D Hover Tilt for Cards and Citation Pills
// ============================================================================
function attachTilt(element, maxDegrees = 4) {
  if (!element || element.dataset.tiltBound === "true") return;
  element.dataset.tiltBound = "true";

  element.addEventListener("pointermove", (e) => {
    if (prefersReducedMotion || e.pointerType === "touch") return;
    const rect = element.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const relX = (e.clientX - rect.left) / rect.width - 0.5;
    const relY = (e.clientY - rect.top) / rect.height - 0.5;
    const rotY = relX * maxDegrees * 2;
    const rotX = -relY * maxDegrees * 2;
    element.style.transform = `rotateX(${rotX.toFixed(2)}deg) rotateY(${rotY.toFixed(2)}deg) translateZ(4px)`;
  });

  element.addEventListener("pointerleave", () => {
    element.style.transform = "";
  });
}

document.querySelectorAll(".tilt-card").forEach((card) => {
  const maxDeg = Number(card.dataset.tiltMax || 3);
  attachTilt(card, maxDeg);
});

// ============================================================================
// Safe Markdown & Citation Formatting
// ============================================================================
function escapeHtml(raw) {
  return raw
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function formatInlineMarkdown(escapedText) {
  let out = escapedText;
  out = out.replace(/`([^`]+)`/g, "<code>$1</code>");
  out = out.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  out = out.replace(
    /\[([a-zA-Z0-9_.-]+(?:\/[a-zA-Z0-9_.-]+)?)\s+([^\]]+)\]/g,
    (full, source, version) => {
      const key = `${source.toLowerCase()} ${version.trim().toLowerCase()}`;
      const matchedUrl = activeCitationUrlMap.get(key);
      if (matchedUrl) {
        return `<a class="inline-cite" href="${escapeHtml(matchedUrl)}" target="_blank" rel="noopener noreferrer">[${source} ${version}]</a>`;
      }
      return `<span class="inline-cite">[${source} ${version}]</span>`;
    }
  );
  return out;
}

function renderSafeMarkdown(rawText, showCursor = false) {
  const escaped = escapeHtml(rawText || "");
  const lines = escaped.split(/\r?\n/);
  const htmlParts = [];
  let inList = false;

  for (const line of lines) {
    const trimmed = line.trim();
    if (!trimmed) {
      if (inList) {
        htmlParts.push("</ul>");
        inList = false;
      }
      continue;
    }

    if (/^[-*]\s+/.test(trimmed)) {
      if (!inList) {
        htmlParts.push("<ul>");
        inList = true;
      }
      const item = formatInlineMarkdown(trimmed.replace(/^[-*]\s+/, ""));
      htmlParts.push(`<li>${item}</li>`);
      continue;
    }

    if (inList) {
      htmlParts.push("</ul>");
      inList = false;
    }

    if (/^###\s+/.test(trimmed)) {
      htmlParts.push(`<h4>${formatInlineMarkdown(trimmed.replace(/^###\s+/, ""))}</h4>`);
    } else if (/^##\s+/.test(trimmed)) {
      htmlParts.push(`<h3>${formatInlineMarkdown(trimmed.replace(/^##\s+/, ""))}</h3>`);
    } else {
      htmlParts.push(`<p>${formatInlineMarkdown(trimmed)}</p>`);
    }
  }

  if (inList) {
    htmlParts.push("</ul>");
  }

  if (showCursor) {
    htmlParts.push('<span class="streaming-cursor" aria-hidden="true"></span>');
  }

  return htmlParts.join("");
}

// ============================================================================
// Health, Sync, and SSE Streaming
// ============================================================================
function showSyncBanner(message, isError = false) {
  syncBanner.textContent = message;
  syncBanner.classList.remove("hidden", "is-error");
  if (isError) {
    syncBanner.classList.add("is-error");
  }
}

function setStreamStatus(label, stateClass) {
  streamStatusEl.textContent = label;
  streamStatusEl.classList.remove("is-streaming", "is-done", "is-error");
  if (stateClass) {
    streamStatusEl.classList.add(stateClass);
  }
}

function renderCitations(citations) {
  citationsContainer.innerHTML = "";
  activeCitationUrlMap = new Map();

  if (!Array.isArray(citations) || citations.length === 0) {
    citationsSection.classList.add("hidden");
    return;
  }

  citationsSection.classList.remove("hidden");
  for (const cite of citations) {
    const repo = cite.repo || "";
    const version = cite.version || "";
    const url = (cite.url || "").trim();
    const isPdf = cite.source_type === "pdf" || !url;

    const pill = document.createElement(isPdf ? "span" : "a");
    pill.className = isPdf ? "citation-pill citation-pill--pdf" : "citation-pill";

    if (!isPdf) {
      if (repo && version) {
        activeCitationUrlMap.set(`${repo.toLowerCase()} ${version.trim().toLowerCase()}`, url);
      }
      pill.href = url;
      pill.target = "_blank";
      pill.rel = "noopener noreferrer";
    } else {
      const kindSpan = document.createElement("span");
      kindSpan.className = "citation-kind";
      kindSpan.textContent = "PDF";
      pill.append(kindSpan);
    }

    const repoSpan = document.createElement("span");
    repoSpan.className = "citation-repo";
    repoSpan.textContent = repo;

    const verSpan = document.createElement("span");
    verSpan.className = "citation-version";
    verSpan.textContent = version;

    pill.append(repoSpan, verSpan);

    if (cite.published_at) {
      const dateSpan = document.createElement("span");
      dateSpan.className = "citation-date";
      dateSpan.textContent = cite.published_at.slice(0, 10);
      pill.append(dateSpan);
    }

    attachTilt(pill, 6);
    citationsContainer.appendChild(pill);
  }
}

function populateSourceFilter(trackedRepos = [], uploadedPdfs = [], selectedValue = null) {
  const current = selectedValue !== null ? selectedValue : repoFilterEl.value;
  repoFilterEl.innerHTML = '<option value="">All Sources</option>';

  if (trackedRepos.length > 0) {
    const repoGroup = document.createElement("optgroup");
    repoGroup.label = "GitHub Repositories";
    for (const repo of trackedRepos) {
      const opt = document.createElement("option");
      opt.value = repo;
      opt.textContent = repo;
      repoGroup.appendChild(opt);
    }
    repoFilterEl.appendChild(repoGroup);
  }

  if (uploadedPdfs.length > 0) {
    const pdfGroup = document.createElement("optgroup");
    pdfGroup.label = "Uploaded PDFs";
    for (const pdfName of uploadedPdfs) {
      const opt = document.createElement("option");
      opt.value = pdfName;
      opt.textContent = pdfName;
      pdfGroup.appendChild(opt);
    }
    repoFilterEl.appendChild(pdfGroup);
  }

  if (current && Array.from(repoFilterEl.options).some((o) => o.value === current)) {
    repoFilterEl.value = current;
  }
}

function addPdfToSourceFilter(filename) {
  if (!filename) return;
  const exists = Array.from(repoFilterEl.options).some((opt) => opt.value === filename);
  if (!exists) {
    let pdfGroup = Array.from(repoFilterEl.querySelectorAll("optgroup")).find(
      (g) => g.label === "Uploaded PDFs"
    );
    if (!pdfGroup) {
      pdfGroup = document.createElement("optgroup");
      pdfGroup.label = "Uploaded PDFs";
      repoFilterEl.appendChild(pdfGroup);
    }
    const opt = document.createElement("option");
    opt.value = filename;
    opt.textContent = filename;
    pdfGroup.appendChild(opt);
  }
  repoFilterEl.value = filename;
}

async function loadHealth() {
  try {
    const res = await fetch("/health");
    if (!res.ok) return;
    const data = await res.json();
    chunksCountEl.textContent = String(data.indexed_chunks ?? 0);

    const tracked = Array.isArray(data.tracked_repos) ? data.tracked_repos : [];
    const pdfs = Array.isArray(data.uploaded_pdfs) ? data.uploaded_pdfs : [];
    if (tracked.length > 0 || pdfs.length > 0) {
      populateSourceFilter(tracked, pdfs);
    }
  } catch (err) {
    console.warn("Health check failed:", err);
  }
}

async function handlePdfUpload(file) {
  if (!file || isUploading) return;
  if (!file.name.toLowerCase().endsWith(".pdf")) {
    showSyncBanner("Upload error: Only .pdf files are supported.", true);
    return;
  }
  if (file.size > 10 * 1024 * 1024) {
    showSyncBanner("Upload error: PDF exceeds the 10 MB size limit.", true);
    return;
  }

  isUploading = true;
  updatePulseIndicator();
  uploadPdfBtn.disabled = true;
  uploadPdfBtn.classList.add("is-loading");
  pdfDropzoneText.textContent = `Uploading & embedding ${file.name}...`;
  showSyncBanner(`Extracting pages and embedding ${file.name}...`);

  try {
    const formData = new FormData();
    formData.append("file", file);

    const res = await fetch("/upload-pdf", {
      method: "POST",
      body: formData,
    });
    const data = await res.json();

    if (!res.ok) {
      throw new Error(data.detail || `Upload failed with HTTP ${res.status}`);
    }

    chunksCountEl.textContent = String(data.total_indexed_chunks ?? 0);
    addPdfToSourceFilter(data.filename);

    const summary = `Uploaded ${data.filename}: +${data.new_chunks_added} new chunks (${data.pages_processed} pages, ${data.skipped_duplicates} duplicates skipped, ${data.total_indexed_chunks} total).`;
    pdfDropzoneText.textContent = `Indexed ${data.filename} (+${data.new_chunks_added} chunks)`;
    showSyncBanner(summary);
  } catch (err) {
    pdfDropzoneText.textContent = "Drop a .pdf here (max 10 MB) or click Upload PDF to index local documents";
    showSyncBanner(`Upload error: ${err.message}`, true);
  } finally {
    isUploading = false;
    uploadPdfBtn.disabled = false;
    uploadPdfBtn.classList.remove("is-loading");
    pdfFileInput.value = "";
    updatePulseIndicator();
  }
}

async function handleSync() {
  if (isSyncing) return;
  isSyncing = true;
  updatePulseIndicator();
  syncBtn.disabled = true;
  syncBtn.classList.add("is-loading");
  showSyncBanner("Fetching latest 2 GitHub releases per tracked repository and embedding new chunks...");

  try {
    const res = await fetch("/sync", { method: "POST" });
    const data = await res.json();

    if (!res.ok) {
      throw new Error(data.detail || `Sync failed with HTTP ${res.status}`);
    }

    chunksCountEl.textContent = String(data.total_indexed_chunks ?? 0);
    const errSuffix =
      Array.isArray(data.errors) && data.errors.length > 0
        ? ` | Warnings: ${data.errors.join("; ")}`
        : "";
    showSyncBanner(
      `Sync ${data.status}: ${data.releases_fetched} releases fetched, +${data.new_chunks_added} new chunks embedded, ${data.skipped_duplicates} duplicates skipped (${data.total_indexed_chunks} total).${errSuffix}`,
      data.status === "error"
    );
  } catch (err) {
    showSyncBanner(`Sync error: ${err.message}`, true);
  } finally {
    isSyncing = false;
    syncBtn.disabled = false;
    syncBtn.classList.remove("is-loading");
    updatePulseIndicator();
  }
}

async function handleAsk(question) {
  const trimmed = question.trim();
  if (!trimmed) return;

  if (activeController) {
    activeController.abort();
  }
  activeController = new AbortController();

  isStreaming = true;
  updatePulseIndicator();
  askBtn.disabled = true;
  setStreamStatus("Streaming", "is-streaming");
  ttftValueEl.textContent = "... ms";
  answerMetaEl.textContent = "";
  renderCitations([]);
  answerOutput.innerHTML = '<span class="streaming-cursor" aria-hidden="true"></span>';

  let rawAnswer = "";
  let gotError = false;

  try {
    const response = await fetch("/ask-stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question: trimmed,
        repo_filter: repoFilterEl.value || null,
        top_k: 6,
      }),
      signal: activeController.signal,
    });

    if (!response.ok || !response.body) {
      throw new Error(`HTTP ${response.status}`);
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    const processFrame = (frameText) => {
      const lines = frameText.split(/\r?\n/);
      let eventName = "message";
      const dataLines = [];

      for (const line of lines) {
        if (line.startsWith("event:")) {
          eventName = line.slice(6).trim();
        } else if (line.startsWith("data:")) {
          dataLines.push(line.slice(5).trim());
        }
      }

      if (dataLines.length === 0) return;
      let payload;
      try {
        payload = JSON.parse(dataLines.join("\n"));
      } catch {
        return;
      }

      const eventType = payload.type || eventName;

      if (eventType === "citations") {
        renderCitations(payload.items || payload.citations || []);
      } else if (eventType === "ttft") {
        const ms = Math.round(payload.ms ?? payload.ttft_ms ?? 0);
        ttftValueEl.textContent = `${ms} ms`;
        answerMetaEl.textContent = `TTFT ${ms} ms`;
      } else if (eventType === "token") {
        rawAnswer += payload.text || "";
        answerOutput.innerHTML = renderSafeMarkdown(rawAnswer, true);
      } else if (eventType === "error") {
        gotError = true;
        isStreaming = false;
        updatePulseIndicator();
        setStreamStatus("Error", "is-error");
        rawAnswer += (rawAnswer ? "\n\n" : "") + `**Error:** ${payload.message || "Unknown stream error"}`;
        answerOutput.innerHTML = renderSafeMarkdown(rawAnswer, false);
      } else if (eventType === "done") {
        isStreaming = false;
        updatePulseIndicator();
        answerOutput.innerHTML = renderSafeMarkdown(rawAnswer, false);
        if (!gotError) {
          setStreamStatus("Grounded", "is-done");
        }
      }
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const frames = buffer.split(/\r?\n\r?\n/);
      buffer = frames.pop() ?? "";
      for (const frame of frames) {
        if (frame.trim()) {
          processFrame(frame);
        }
      }
    }

    if (buffer.trim()) {
      processFrame(buffer);
    }
    answerOutput.innerHTML = renderSafeMarkdown(rawAnswer, false);
    if (!gotError) {
      setStreamStatus("Grounded", "is-done");
    }
  } catch (err) {
    if (err.name !== "AbortError") {
      setStreamStatus("Error", "is-error");
      answerOutput.innerHTML = renderSafeMarkdown(`**Stream error:** ${err.message}`, false);
    }
  } finally {
    isStreaming = false;
    askBtn.disabled = false;
    activeController = null;
    updatePulseIndicator();
  }
}

// Event Listeners
syncBtn.addEventListener("click", handleSync);

uploadPdfBtn.addEventListener("click", (e) => {
  e.stopPropagation();
  pdfFileInput.click();
});

pdfDropzone.addEventListener("click", () => {
  pdfFileInput.click();
});

pdfDropzone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    pdfFileInput.click();
  }
});

pdfFileInput.addEventListener("change", () => {
  const file = pdfFileInput.files?.[0];
  if (file) handlePdfUpload(file);
});

pdfDropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  pdfDropzone.classList.add("is-dragover");
});

pdfDropzone.addEventListener("dragleave", () => {
  pdfDropzone.classList.remove("is-dragover");
});

pdfDropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  pdfDropzone.classList.remove("is-dragover");
  const file = e.dataTransfer?.files?.[0];
  if (file) handlePdfUpload(file);
});

askForm.addEventListener("submit", (e) => {
  e.preventDefault();
  handleAsk(questionInput.value);
});

questionInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    askForm.requestSubmit();
  }
});

const PROMPT_REPO_FALLBACKS = [
  { match: "fastapi", repo: "fastapi/fastapi" },
  { match: "python-genai", repo: "googleapis/python-genai" },
  { match: "transformers", repo: "huggingface/transformers" },
];

document.querySelectorAll(".prompt-chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    const promptText = chip.dataset.prompt || "";
    const labelText = (chip.textContent || "").toLowerCase();
    const targetRepo =
      chip.dataset.repo ||
      PROMPT_REPO_FALLBACKS.find(
        (entry) => labelText.includes(entry.match) || promptText.toLowerCase().includes(entry.match)
      )?.repo ||
      "";

    if (targetRepo && Array.from(repoFilterEl.options).some((opt) => opt.value === targetRepo)) {
      repoFilterEl.value = targetRepo;
    }

    questionInput.value = promptText;
    questionInput.focus();
  });
});

// Initialize
initThreeBackground();
loadHealth();
