const state = {
  meetings: [],
  selected: null,
  mode: "web",
  listening: false,
  recognition: null,
  recorder: null,
  chunks: [],
  baseText: "",
  captureStartedAt: null,
};

const suggestions = [
  "What did we decide about the database?",
  "What are the action items?",
  "Who is updating the alert rule?",
  "Summarize the checkout incident",
];

const listEl = document.querySelector("#meeting-list");
const briefEl = document.querySelector("#brief");
const scopeEl = document.querySelector("#scope");
const box = document.querySelector("#transcript");
const titleInput = document.querySelector("#title");
const voiceStatus = document.querySelector("#voice-status");
const micBtn = document.querySelector("#mic");
const thread = document.querySelector("#thread");

document.querySelectorAll("[data-mode]").forEach((button) => {
  button.addEventListener("click", () => setMode(button.dataset.mode));
});
micBtn.addEventListener("click", toggleMic);
document.querySelector("#index-text").addEventListener("click", indexText);
document.querySelector("#file").addEventListener("change", uploadFile);
document.querySelector("#load-samples").addEventListener("click", loadSamples);
document.querySelector("#ask-form").addEventListener("submit", ask);
scopeEl.addEventListener("change", () => {
  const id = scopeEl.value;
  if (id) selectMeeting(id);
});

const chips = document.querySelector("#chips");
suggestions.forEach((text) => {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "chip";
  button.textContent = text;
  button.addEventListener("click", () => {
    document.querySelector("#question").value = text;
    document.querySelector("#ask-form").requestSubmit();
  });
  chips.appendChild(button);
});

function setMode(mode) {
  stopListening();
  state.mode = mode;
  document.querySelectorAll("[data-mode]").forEach((button) => {
    button.classList.toggle("on", button.dataset.mode === mode);
  });
  setVoice("Idle");
}

function setVoice(text) {
  voiceStatus.textContent = text;
}

async function toggleMic() {
  if (state.listening) {
    stopListening();
    return;
  }
  if (state.mode === "zipformer") startZipformer();
  else if (state.mode === "whisper") startWhisper();
  else startWebSpeech();
}

function formatCaptureTs(elapsedMs) {
  const total = Math.max(0, Math.floor(elapsedMs / 1000));
  const h = String(Math.floor(total / 3600)).padStart(2, "0");
  const m = String(Math.floor((total % 3600) / 60)).padStart(2, "0");
  const s = String(total % 60).padStart(2, "0");
  return `${h}:${m}:${s}`;
}

function beginSpeakerTurn() {
  if (!box.value.trim()) state.captureStartedAt = null;
  if (!state.captureStartedAt) state.captureStartedAt = Date.now();
  const ts = formatCaptureTs(Date.now() - state.captureStartedAt);
  const line = `[${ts}] Speaker: `;
  const current = box.value.replace(/\s+$/, "");
  box.value = current ? `${current}\n${line}` : line;
  state.baseText = box.value;
}

function startWebSpeech() {
  const Rec = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!Rec) {
    setVoice("This browser has no Web Speech API. Use Zipformer or Whisper, or try Chrome or Edge.");
    return;
  }
  const recognition = new Rec();
  recognition.continuous = true;
  recognition.interimResults = true;
  recognition.lang = "en-US";
  beginSpeakerTurn();
  state.recognition = recognition;
  state.listening = true;
  renderMic();
  recognition.onresult = (event) => {
    let spokenBits = "";
    for (let i = 0; i < event.results.length; i += 1) {
      spokenBits += event.results[i][0].transcript;
      if (event.results[i].isFinal) spokenBits += " ";
    }
    const spoken = spokenBits.trim();
    box.value = spoken ? `${state.baseText}${spoken}` : state.baseText;
  };
  recognition.onerror = (event) => {
    const blocked = event.error === "not-allowed" || event.error === "service-not-allowed";
    if (blocked) state.listening = false;
    setVoice(blocked ? "Microphone permission blocked." : `Speech error: ${event.error}`);
    renderMic();
  };
  recognition.onend = () => {
    if (state.listening && state.mode === "web") {
      try { recognition.start(); } catch (_err) { state.listening = false; renderMic(); }
    }
  };
  recognition.start();
  setVoice("Listening with Web Speech. Text lands in the box only.");
}

async function startZipformer() {
  if (!navigator.mediaDevices || !window.AudioContext) {
    setVoice("This browser cannot stream audio to Zipformer.");
    return;
  }
  const audioCtx = new AudioContext();
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true },
    });
    await audioCtx.resume();
  } catch (_err) {
    audioCtx.close();
    setVoice("Microphone permission blocked.");
    return;
  }
  beginSpeakerTurn();
  const source = audioCtx.createMediaStreamSource(stream);
  const processor = audioCtx.createScriptProcessor(4096, 1, 1);
  const mute = audioCtx.createGain();
  mute.gain.value = 0;
  source.connect(processor);
  processor.connect(mute);
  mute.connect(audioCtx.destination);

  const proto = location.protocol === "https:" ? "wss" : "ws";
  const socket = new WebSocket(`${proto}://${location.host}/api/transcribe/stream`);
  state.socket = socket;
  state.listening = true;
  state.zipformerReady = false;
  renderMic();
  setVoice("Connecting to local Zipformer…");

  processor.onaudioprocess = (event) => {
    if (!state.listening || !state.zipformerReady || socket.readyState !== WebSocket.OPEN) return;
    const resampled = resampleTo16k(event.inputBuffer.getChannelData(0), audioCtx.sampleRate);
    if (resampled.length) socket.send(resampled.buffer);
  };

  socket.onmessage = (event) => {
    let msg;
    try { msg = JSON.parse(event.data); } catch (_err) { return; }
    if (msg.error) {
      setVoice(msg.error);
      return;
    }
    if (msg.status === "loading") {
      setVoice("Loading Zipformer. The first run downloads the ONNX model.");
      return;
    }
    if (msg.status === "ready") state.zipformerReady = true;
    if (msg.status === "ready" && !msg.partial && !msg.committed) {
      setVoice("Listening. Words appear in the box as you speak.");
    }
    if (msg.committed || msg.partial) paintLive(msg);
  };
  socket.onerror = () => setVoice("Could not reach the Zipformer stream.");
  socket.onclose = () => {
    state.zipformerReady = false;
    if (!state.listening) setVoice("In the box. Index it only if you want it searchable.");
  };

  state.stopAudio = () => {
    processor.onaudioprocess = null;
    processor.disconnect();
    source.disconnect();
    mute.disconnect();
    stream.getTracks().forEach((track) => track.stop());
    audioCtx.close();
    if (socket.readyState === WebSocket.OPEN) socket.send("stop");
    else socket.close();
  };
}

async function startWhisper() {
  if (!navigator.mediaDevices || !window.MediaRecorder) {
    setVoice("This browser cannot record audio for Whisper.");
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    beginSpeakerTurn();
    const mime = MediaRecorder.isTypeSupported("audio/webm") ? "audio/webm" : "";
    const recorder = new MediaRecorder(stream, mime ? { mimeType: mime } : undefined);
    state.recorder = recorder;
    state.chunks = [];
    state.listening = true;
    renderMic();
    setVoice("Recording. Whisper writes into the box after you stop.");
    recorder.ondataavailable = (event) => {
      if (event.data && event.data.size) state.chunks.push(event.data);
    };
    recorder.onstop = async () => {
      stream.getTracks().forEach((track) => track.stop());
      const blob = new Blob(state.chunks, { type: recorder.mimeType || "audio/webm" });
      await sendWhisper(blob);
    };
    recorder.start();
  } catch (_err) {
    state.listening = false;
    renderMic();
    setVoice("Microphone permission blocked.");
  }
}

async function sendWhisper(blob) {
  setVoice("Whisper is transcribing on this machine…");
  const body = new FormData();
  const name = (blob.type || "").includes("webm") ? "speech.webm" : "speech.wav";
  body.append("audio", blob, name);
  try {
    const payload = await api("/api/transcribe", { method: "POST", body });
    const addition = (payload.text || "").trim();
    if (!addition) {
      setVoice("Whisper returned no words. Try a longer phrase.");
      return;
    }
    box.value = `${state.baseText}${addition}`;
    setVoice("Whisper wrote into the text box. Index it only if you want it searchable.");
  } catch (err) {
    setVoice(err.message);
  }
}

function paintLive(msg) {
  const live = [msg.committed, msg.partial].filter(Boolean).join(" ").trim();
  box.value = live ? `${state.baseText}${live}` : state.baseText;
}

function resampleTo16k(input, fromRate) {
  if (fromRate === 16000) return new Float32Array(input);
  const ratio = fromRate / 16000;
  const length = Math.max(0, Math.floor(input.length / ratio));
  const out = new Float32Array(length);
  for (let i = 0; i < length; i += 1) {
    const pos = i * ratio;
    const left = Math.floor(pos);
    const right = Math.min(left + 1, input.length - 1);
    const weight = pos - left;
    out[i] = input[left] * (1 - weight) + input[right] * weight;
  }
  return out;
}

function stopListening() {
  state.listening = false;
  if (state.recognition) {
    state.recognition.onend = null;
    try { state.recognition.stop(); } catch (_err) { /* already stopped */ }
    state.recognition = null;
  }
  if (state.stopAudio) {
    const stopAudio = state.stopAudio;
    state.stopAudio = null;
    stopAudio();
  }
  if (state.recorder && state.recorder.state !== "inactive") {
    state.recorder.stop();
  }
  state.recorder = null;
  renderMic();
}

function renderMic() {
  micBtn.textContent = state.listening ? "Stop" : "Start listening";
  micBtn.classList.toggle("live", state.listening);
}

async function indexText() {
  const text = box.value.trim();
  if (!text) {
    setVoice("The text box is empty.");
    return;
  }
  const meeting = await api("/api/meetings", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ title: titleInput.value.trim(), text }),
  });
  await refresh();
  selectMeeting(meeting.id);
  state.captureStartedAt = null;
}

async function uploadFile(event) {
  const file = event.target.files && event.target.files[0];
  event.target.value = "";
  if (!file) return;
  const body = new FormData();
  body.append("file", file);
  if (titleInput.value.trim()) body.append("title", titleInput.value.trim());
  const meeting = await api("/api/meetings/upload", { method: "POST", body });
  await refresh();
  selectMeeting(meeting.id);
}

async function loadSamples() {
  await api("/api/samples", { method: "POST" });
  await refresh();
}

async function ask(event) {
  event.preventDefault();
  const question = document.querySelector("#question").value.trim();
  if (!question) return;
  const button = document.querySelector("#ask-btn");
  button.disabled = true;
  try {
    const payload = await api("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, meeting_id: scopeEl.value || null }),
    });
    renderAnswer(question, payload);
  } catch (err) {
    renderError(question, err.message);
  } finally {
    button.disabled = false;
  }
}

function renderAnswer(question, payload) {
  const block = document.createElement("article");
  block.className = "bubble";
  const q = document.createElement("p");
  q.className = "q";
  q.textContent = question;
  const a = document.createElement("p");
  a.className = "a";
  a.textContent = payload.answer;
  block.append(q, a);
  (payload.points || []).forEach((point) => {
    const line = document.createElement("p");
    line.className = "point";
    const who = document.createElement("span");
    who.className = "who";
    const bits = [point.speaker, point.timestamp, point.meeting_title].filter(Boolean);
    if (point.owner && point.owner !== point.speaker) bits.push(`owner ${point.owner}`);
    if (point.due) bits.push(`due ${point.due}`);
    who.textContent = bits.join(" · ");
    line.append(who, document.createTextNode(point.text));
    block.append(line);
  });
  const note = document.createElement("p");
  note.className = "note";
  note.textContent = payload.grounded
    ? `Quoted from the transcript · ${payload.phrased_by === "ollama" ? "lead-in phrased by local Ollama" : "lead-in written from the quotes"}`
    : "No matching lines";
  block.append(note);
  thread.prepend(block);
}

function renderError(question, message) {
  const block = document.createElement("article");
  block.className = "bubble";
  const q = document.createElement("p");
  q.className = "q";
  q.textContent = question;
  const a = document.createElement("p");
  a.className = "a";
  a.textContent = message;
  block.append(q, a);
  thread.prepend(block);
}

async function refresh() {
  const payload = await api("/api/meetings");
  state.meetings = payload.meetings || [];
  renderList();
  renderScope();
}

function renderList() {
  listEl.textContent = "";
  if (!state.meetings.length) {
    const item = document.createElement("li");
    item.className = "meta";
    item.textContent = "No meetings yet.";
    listEl.append(item);
    return;
  }
  state.meetings.forEach((meeting) => {
    const item = document.createElement("li");
    const button = document.createElement("button");
    button.type = "button";
    button.className = "meeting";
    if (meeting.id === state.selected) button.classList.add("selected");
    const title = document.createElement("strong");
    title.textContent = meeting.title;
    const meta = document.createElement("span");
    const when = meeting.date ? `${meeting.date} · ` : "";
    meta.textContent = `${when}${meeting.turn_count} turns · ${(meeting.speakers || []).join(", ")}`;
    button.append(title, meta);
    button.addEventListener("click", () => selectMeeting(meeting.id));
    item.append(button);
    listEl.append(item);
  });
}

function renderScope() {
  const current = scopeEl.value;
  scopeEl.textContent = "";
  const all = document.createElement("option");
  all.value = "";
  all.textContent = "All meetings";
  scopeEl.append(all);
  state.meetings.forEach((meeting) => {
    const option = document.createElement("option");
    option.value = meeting.id;
    option.textContent = meeting.title;
    scopeEl.append(option);
  });
  const stillThere = [...scopeEl.options].some((option) => option.value === current);
  scopeEl.value = stillThere ? current : (state.selected || "");
}

async function selectMeeting(id) {
  state.selected = id;
  scopeEl.value = id;
  renderList();
  const meeting = await api(`/api/meetings/${id}`);
  renderBrief(meeting);
}

function renderBrief(meeting) {
  briefEl.textContent = "";
  const head = document.createElement("div");
  head.className = "panel-head";
  const title = document.createElement("h2");
  title.textContent = meeting.title;
  head.append(title);
  briefEl.append(head);
  const meta = document.createElement("p");
  meta.className = "meta";
  const clock = meeting.timed ? "Timestamps from the file" : "No timestamps in the source — clocks were filled in";
  meta.textContent = `${meeting.date || "Undated"} · ${clock}`;
  briefEl.append(meta);

  const grid = document.createElement("div");
  grid.className = "cards";
  grid.append(card("Decisions", meeting.decisions || [], false));
  grid.append(card("Action items", meeting.actions || [], true));
  briefEl.append(grid);

  const label = document.createElement("h3");
  label.textContent = "Transcript";
  const pre = document.createElement("pre");
  pre.className = "transcript-view";
  pre.textContent = meeting.transcript || "";
  const remove = document.createElement("button");
  remove.type = "button";
  remove.className = "danger";
  remove.textContent = "Remove this meeting";
  remove.addEventListener("click", async () => {
    await api(`/api/meetings/${meeting.id}`, { method: "DELETE" });
    state.selected = null;
    briefEl.textContent = "";
    const empty = document.createElement("p");
    empty.className = "empty";
    empty.textContent = "Select a meeting to see its decisions, action items, and transcript.";
    briefEl.append(empty);
    await refresh();
  });
  briefEl.append(label, pre, remove);
}

function card(heading, items, isAction) {
  const wrap = document.createElement("article");
  wrap.className = "card";
  const kicker = document.createElement("p");
  kicker.className = "kicker";
  kicker.textContent = heading;
  wrap.append(kicker);
  if (!items.length) {
    const none = document.createElement("p");
    none.textContent = "None detected.";
    wrap.append(none);
    return wrap;
  }
  items.forEach((item) => {
    const p = document.createElement("p");
    const who = document.createElement("strong");
    let label = `${item.speaker} · ${item.timestamp}`;
    if (isAction && item.owner && item.owner !== item.speaker) label += ` · owner ${item.owner}`;
    if (isAction && item.due) label += ` · by ${item.due}`;
    who.textContent = label;
    p.append(who);
    p.append(document.createTextNode(` — ${item.text}`));
    wrap.append(p);
  });
  return wrap;
}

async function api(url, options) {
  const response = await fetch(url, options);
  let payload = null;
  try { payload = await response.json(); } catch (_err) { payload = null; }
  if (!response.ok) {
    const detail = payload && (payload.detail || payload.message);
    throw new Error(typeof detail === "string" ? detail : `Request failed (${response.status})`);
  }
  return payload;
}

async function loadHealth() {
  try {
    const health = await api("/api/health");
    const ollama = health.ollama ? "Ollama phrasing on" : "extractive answers";
    document.querySelector("#health").textContent =
      `Web default · Zipformer and Whisper local · ${ollama} · ${health.meetings} meetings`;
  } catch (_err) {
    document.querySelector("#health").textContent = "API is not responding.";
  }
}

refresh()
  .then(() => {
    if (state.meetings[0]) return selectMeeting(state.meetings[0].id);
    return undefined;
  })
  .catch((err) => {
    listEl.textContent = err.message;
  });
loadHealth();
