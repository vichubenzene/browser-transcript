import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../api.ts";

export type SpeechMode = "web" | "zipformer" | "whisper";

interface RecognitionResultList {
  length: number;
  [index: number]: { isFinal: boolean; 0: { transcript: string } };
}

interface Recognition {
  continuous: boolean;
  interimResults: boolean;
  lang: string;
  onresult: ((event: { results: RecognitionResultList }) => void) | null;
  onerror: ((event: { error: string }) => void) | null;
  onend: (() => void) | null;
  start(): void;
  stop(): void;
}

type RecognitionConstructor = new () => Recognition;

declare global {
  interface Window {
    SpeechRecognition?: RecognitionConstructor;
    webkitSpeechRecognition?: RecognitionConstructor;
  }
}

interface ZipformerMessage {
  status?: "loading" | "ready";
  error?: string;
  committed?: string;
  partial?: string;
}

function formatCaptureTs(elapsedMs: number): string {
  const total = Math.max(0, Math.floor(elapsedMs / 1000));
  const h = String(Math.floor(total / 3600)).padStart(2, "0");
  const m = String(Math.floor((total % 3600) / 60)).padStart(2, "0");
  const s = String(total % 60).padStart(2, "0");
  return `${h}:${m}:${s}`;
}

function resampleTo16k(input: Float32Array, fromRate: number): Float32Array {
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

/**
 * Three speech engines that all write into the same transcript box.
 * Each Start opens a new `[hh:mm:ss] Speaker: ` line; recognised words are appended after it.
 */
export function useSpeech(text: string, setText: (value: string) => void) {
  const [mode, setModeState] = useState<SpeechMode>("web");
  const [listening, setListening] = useState(false);
  const [status, setStatus] = useState("Idle");

  const textRef = useRef(text);
  const baseText = useRef("");
  const startedAt = useRef<number | null>(null);
  const listeningRef = useRef(false);
  const modeRef = useRef(mode);
  const recognition = useRef<Recognition | null>(null);
  const recorder = useRef<MediaRecorder | null>(null);
  const stopAudio = useRef<(() => void) | null>(null);

  useEffect(() => { textRef.current = text; }, [text]);

  const markListening = (value: boolean) => {
    listeningRef.current = value;
    setListening(value);
  };

  const beginSpeakerTurn = () => {
    const current = textRef.current;
    if (!current.trim()) startedAt.current = null;
    if (!startedAt.current) startedAt.current = Date.now();
    const line = `[${formatCaptureTs(Date.now() - startedAt.current)}] Speaker: `;
    const trimmed = current.replace(/\s+$/, "");
    const next = trimmed ? `${trimmed}\n${line}` : line;
    baseText.current = next;
    textRef.current = next;
    setText(next);
  };

  const write = (addition: string) => {
    const next = addition ? `${baseText.current}${addition}` : baseText.current;
    textRef.current = next;
    setText(next);
  };

  const stop = useCallback(() => {
    markListening(false);
    if (recognition.current) {
      recognition.current.onend = null;
      try { recognition.current.stop(); } catch (_err) { /* already stopped */ }
      recognition.current = null;
    }
    if (stopAudio.current) {
      const fn = stopAudio.current;
      stopAudio.current = null;
      fn();
    }
    if (recorder.current && recorder.current.state !== "inactive") recorder.current.stop();
    recorder.current = null;
  }, []);

  useEffect(() => stop, [stop]);

  const startWebSpeech = () => {
    const Rec = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!Rec) {
      setStatus("This browser has no Web Speech API. Use Zipformer or Whisper, or try Chrome or Edge.");
      return;
    }
    const rec = new Rec();
    rec.continuous = true;
    rec.interimResults = true;
    rec.lang = "en-US";
    beginSpeakerTurn();
    recognition.current = rec;
    markListening(true);
    rec.onresult = (event) => {
      let spoken = "";
      for (let i = 0; i < event.results.length; i += 1) {
        spoken += event.results[i][0].transcript;
        if (event.results[i].isFinal) spoken += " ";
      }
      write(spoken.trim());
    };
    rec.onerror = (event) => {
      const blocked = event.error === "not-allowed" || event.error === "service-not-allowed";
      if (blocked) markListening(false);
      setStatus(blocked ? "Microphone permission blocked." : `Speech error: ${event.error}`);
    };
    rec.onend = () => {
      if (listeningRef.current && modeRef.current === "web") {
        try { rec.start(); } catch (_err) { markListening(false); }
      }
    };
    rec.start();
    setStatus("Listening with Web Speech. Text lands in the box only.");
  };

  const startZipformer = async () => {
    if (!navigator.mediaDevices || !window.AudioContext) {
      setStatus("This browser cannot stream audio to Zipformer.");
      return;
    }
    const audioCtx = new AudioContext();
    let stream: MediaStream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true },
      });
      await audioCtx.resume();
    } catch (_err) {
      audioCtx.close();
      setStatus("Microphone permission blocked.");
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

    const proto = window.location.protocol === "https:" ? "wss" : "ws";
    const socket = new WebSocket(`${proto}://${window.location.host}/api/transcribe/stream`);
    let ready = false;
    markListening(true);
    setStatus("Connecting to local Zipformer…");

    processor.onaudioprocess = (event) => {
      if (!listeningRef.current || !ready || socket.readyState !== WebSocket.OPEN) return;
      const resampled = resampleTo16k(event.inputBuffer.getChannelData(0), audioCtx.sampleRate);
      if (resampled.length) socket.send(resampled.buffer);
    };
    socket.onmessage = (event) => {
      let msg: ZipformerMessage;
      try { msg = JSON.parse(event.data); } catch (_err) { return; }
      if (msg.error) { setStatus(msg.error); return; }
      if (msg.status === "loading") {
        setStatus("Loading Zipformer. The first run downloads the ONNX model.");
        return;
      }
      if (msg.status === "ready") ready = true;
      if (msg.status === "ready" && !msg.partial && !msg.committed) {
        setStatus("Listening. Words appear in the box as you speak.");
      }
      if (msg.committed || msg.partial) {
        write([msg.committed, msg.partial].filter(Boolean).join(" ").trim());
      }
    };
    socket.onerror = () => setStatus("Could not reach the Zipformer stream.");
    socket.onclose = () => {
      ready = false;
      if (!listeningRef.current) setStatus("In the box. Index it only if you want it searchable.");
    };

    stopAudio.current = () => {
      processor.onaudioprocess = null;
      processor.disconnect();
      source.disconnect();
      mute.disconnect();
      stream.getTracks().forEach((track) => track.stop());
      audioCtx.close();
      if (socket.readyState === WebSocket.OPEN) socket.send("stop");
      else socket.close();
    };
  };

  const sendWhisper = async (blob: Blob) => {
    setStatus("Whisper is transcribing on this machine…");
    const body = new FormData();
    body.append("audio", blob, (blob.type || "").includes("webm") ? "speech.webm" : "speech.wav");
    try {
      const payload = await api<{ text?: string }>("/api/transcribe", { method: "POST", body });
      const addition = (payload.text || "").trim();
      if (!addition) {
        setStatus("Whisper returned no words. Try a longer phrase.");
        return;
      }
      write(addition);
      setStatus("Whisper wrote into the text box. Index it only if you want it searchable.");
    } catch (err) {
      setStatus((err as Error).message);
    }
  };

  const startWhisper = async () => {
    if (!navigator.mediaDevices || !window.MediaRecorder) {
      setStatus("This browser cannot record audio for Whisper.");
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      beginSpeakerTurn();
      const mime = MediaRecorder.isTypeSupported("audio/webm") ? "audio/webm" : "";
      const rec = new MediaRecorder(stream, mime ? { mimeType: mime } : undefined);
      const chunks: Blob[] = [];
      recorder.current = rec;
      markListening(true);
      setStatus("Recording. Whisper writes into the box after you stop.");
      rec.ondataavailable = (event) => {
        if (event.data && event.data.size) chunks.push(event.data);
      };
      rec.onstop = () => {
        stream.getTracks().forEach((track) => track.stop());
        sendWhisper(new Blob(chunks, { type: rec.mimeType || "audio/webm" }));
      };
      rec.start();
    } catch (_err) {
      markListening(false);
      setStatus("Microphone permission blocked.");
    }
  };

  const toggle = () => {
    if (listeningRef.current) {
      stop();
      return;
    }
    if (modeRef.current === "zipformer") startZipformer();
    else if (modeRef.current === "whisper") startWhisper();
    else startWebSpeech();
  };

  const setMode = (next: SpeechMode) => {
    stop();
    modeRef.current = next;
    setModeState(next);
    setStatus("Idle");
  };

  const resetClock = () => { startedAt.current = null; };

  return { mode, setMode, listening, status, setStatus, toggle, resetClock };
}
