// A small MP4 writer for the turntable videos: one video track, every frame given by hand.
// Recording the view as it plays would stutter on a big ship; drawing and encoding frame by
// frame gives a smooth video on any PC, however long each frame takes.

const u8 = (...v) => new Uint8Array(v);
const u16 = (v) => u8(v >> 8 & 255, v & 255);
const u32 = (v) => u8(v >>> 24 & 255, v >>> 16 & 255, v >>> 8 & 255, v & 255);
const text = (s) => new TextEncoder().encode(s);
function join(...parts) {
  const out = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
  let at = 0;
  for (const p of parts) { out.set(p, at); at += p.length; }
  return out;
}
const box = (type, ...parts) => { const b = join(...parts); return join(u32(b.length + 8), text(type), b); };
const full = (type, flags, ...parts) => box(type, u32(flags), ...parts);
const MATRIX = join(u32(0x10000), u32(0), u32(0), u32(0), u32(0x10000), u32(0), u32(0), u32(0), u32(0x40000000));

// samples: [{data, key}], all lasting 1/fps; config: the encoder's codec notes (avcC), or
// null for VP9. Returns the whole file.
export function mp4({ width, height, fps, samples, config }) {
  const scale = fps * 1000, each = 1000, length = samples.length * each;
  const note = config ? box("avcC", config)
    : full("vpcC", 0x1000000, u8(0, 41, 8 << 4 | 1 << 1, 1, 1, 1), u16(0));   // profile 0, level 4.1, 8 bit, 4:2:0, BT.709
  const entry = box(config ? "avc1" : "vp09", new Uint8Array(6), u16(1), new Uint8Array(16), u16(width), u16(height),
    u32(0x480000), u32(0x480000), u32(0), u16(1), new Uint8Array(32), u16(24), u16(0xffff), note);
  const keys = samples.map((s, i) => (s.key ? i + 1 : 0)).filter(Boolean);
  const head = (at) => box("moov",
    full("mvhd", 0, u32(0), u32(0), u32(scale), u32(length), u32(0x10000), u16(0x100), new Uint8Array(10), MATRIX, new Uint8Array(24), u32(2)),
    box("trak",
      full("tkhd", 3, u32(0), u32(0), u32(1), u32(0), u32(length), new Uint8Array(8), u16(0), u16(0), u16(0), u16(0), MATRIX,
        u32(width << 16), u32(height << 16)),
      box("mdia",
        full("mdhd", 0, u32(0), u32(0), u32(scale), u32(length), u16(0x55c4), u16(0)),
        full("hdlr", 0, u32(0), text("vide"), new Uint8Array(12), text("video\0")),
        box("minf", full("vmhd", 1, new Uint8Array(8)), box("dinf", full("dref", 0, u32(1), full("url ", 1))),
          box("stbl", full("stsd", 0, u32(1), entry),
            full("stts", 0, u32(1), u32(samples.length), u32(each)),
            full("stss", 0, u32(keys.length), ...keys.map(u32)),
            full("stsc", 0, u32(1), u32(1), u32(samples.length), u32(1)),
            full("stsz", 0, u32(0), u32(samples.length), ...samples.map((s) => u32(s.data.length))),
            full("stco", 0, u32(1), u32(at)))))));
  const type = box("ftyp", text("isom"), u32(512), text("isomiso2mp41"));
  const at = type.length + head(0).length + 8;
  return new Blob([type, head(at), u32(samples.reduce((n, s) => n + s.data.length, 8)), text("mdat"), ...samples.map((s) => s.data)],
    { type: "video/mp4" });
}

// The first codec this PC can write at that size: H.264 plays everywhere, VP9 is always there.
export async function pickCodec(width, height, fps) {
  const bitrate = Math.round(width * height * fps * 0.16);
  for (const codec of ["avc1.640033", "avc1.64002a", "avc1.4d002a", "vp09.00.41.08"])
    for (const hardwareAcceleration of ["no-preference", "prefer-software"]) {
      const config = { codec, width, height, bitrate, framerate: fps, hardwareAcceleration, latencyMode: "quality",
        ...(codec.startsWith("avc") ? { avc: { format: "avc" } } : {}) };
      try { if ((await VideoEncoder.isConfigSupported(config)).supported) return config; } catch { /* try the next */ }
    }
  return null;
}

// draw(i) paints frame i on the canvas; step(share) says how far it is, and stops the video
// by returning false.
export async function record(canvas, { fps, frames, draw, step }) {
  const { width, height } = canvas;
  if (!("VideoEncoder" in window)) throw new Error("this browser can't write videos");
  const setup = await pickCodec(width, height, fps);
  if (!setup) throw new Error("no video encoder on this PC");
  const samples = [];
  let config = null, failed = null;
  const encoder = new VideoEncoder({
    output(chunk, meta) {
      const data = new Uint8Array(chunk.byteLength);
      chunk.copyTo(data);
      samples.push({ data, key: chunk.type === "key" });
      const d = meta && meta.decoderConfig && meta.decoderConfig.description;
      if (d && setup.codec.startsWith("avc")) config = new Uint8Array(d.buffer ? d.buffer.slice(d.byteOffset, d.byteOffset + d.byteLength) : d.slice(0));
    },
    error(e) { failed = e; },
  });
  encoder.configure(setup);
  try {
    for (let i = 0; i < frames; i++) {
      draw(i);
      const frame = new VideoFrame(canvas, { timestamp: Math.round(i * 1e6 / fps), duration: Math.round(1e6 / fps) });
      encoder.encode(frame, { keyFrame: i % (fps * 2) === 0 });
      frame.close();
      if (step(i / frames) === false) return null;
      do await new Promise((r) => setTimeout(r)); while (encoder.encodeQueueSize > 4 && !failed);
      if (failed) throw failed;
    }
    await encoder.flush();
    if (failed) throw failed;
  } finally {
    if (encoder.state !== "closed") encoder.close();
  }
  return mp4({ width, height, fps, samples, config });
}
