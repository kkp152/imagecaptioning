(() => {
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("file");
  const previewWrap = document.getElementById("preview-wrap");
  const preview = document.getElementById("preview");
  const btnCompare = document.getElementById("btn-compare");
  const btnSingle = document.getElementById("btn-single");
  const modelSelect = document.getElementById("model-select");
  const statusEl = document.getElementById("status");
  const outSingle = document.getElementById("out-single");
  const outCompare = document.getElementById("out-compare");
  const captionSingle = document.getElementById("caption-single");
  const capBlip = document.getElementById("cap-blip");
  const capGit = document.getElementById("cap-git");
  const btnSpeakSingle = document.getElementById("btn-speak-single");

  let currentFile = null;

  function setStatus(msg) {
    statusEl.textContent = msg || "";
  }

  function enableActions(on) {
    btnCompare.disabled = !on;
    btnSingle.disabled = !on;
  }

  function pickFile(file) {
    if (!file || !file.type.startsWith("image/")) {
      setStatus("Please choose an image file.");
      return;
    }
    currentFile = file;
    const url = URL.createObjectURL(file);
    preview.src = url;
    preview.onload = () => URL.revokeObjectURL(url);
    previewWrap.classList.remove("hidden");
    enableActions(true);
    outSingle.classList.add("hidden");
    outCompare.classList.add("hidden");
    setStatus("");
  }

  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });
  fileInput.addEventListener("change", () => {
    const f = fileInput.files && fileInput.files[0];
    if (f) pickFile(f);
  });

  ["dragenter", "dragover"].forEach((ev) => {
    dropzone.addEventListener(ev, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropzone.classList.add("drag");
    });
  });
  ["dragleave", "drop"].forEach((ev) => {
    dropzone.addEventListener(ev, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropzone.classList.remove("drag");
    });
  });
  dropzone.addEventListener("drop", (e) => {
    const f = e.dataTransfer.files && e.dataTransfer.files[0];
    if (f) pickFile(f);
  });

  async function postForm(path, extra) {
    const fd = new FormData();
    fd.append("file", currentFile);
    if (extra) Object.entries(extra).forEach(([k, v]) => fd.append(k, v));
    const res = await fetch(path, { method: "POST", body: fd });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || res.statusText || "Request failed");
    }
    return res.json();
  }

  btnCompare.addEventListener("click", async () => {
    if (!currentFile) return;
    setStatus("Loading models / generating captions (first run may take several minutes)…");
    btnCompare.disabled = true;
    btnSingle.disabled = true;
    try {
      const data = await postForm("/api/compare");
      capBlip.textContent = data.captions.blip;
      capGit.textContent = data.captions.git;
      outCompare.classList.remove("hidden");
      outSingle.classList.add("hidden");
      setStatus("Done.");
    } catch (e) {
      setStatus(String(e.message || e));
    } finally {
      enableActions(true);
    }
  });

  btnSingle.addEventListener("click", async () => {
    if (!currentFile) return;
    const model = modelSelect.value;
    setStatus("Generating caption…");
    btnCompare.disabled = true;
    btnSingle.disabled = true;
    try {
      const fd = new FormData();
      fd.append("file", currentFile);
      const res = await fetch(`/api/caption?model=${encodeURIComponent(model)}`, {
        method: "POST",
        body: fd,
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || res.statusText);
      }
      const data = await res.json();
      captionSingle.textContent = data.caption;
      outSingle.classList.remove("hidden");
      outCompare.classList.add("hidden");
      setStatus("Done.");
    } catch (e) {
      setStatus(String(e.message || e));
    } finally {
      enableActions(true);
    }
  });

  function speak(text) {
    if (!text || !window.speechSynthesis) return;
    window.speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(text);
    u.lang = "en-US";
    window.speechSynthesis.speak(u);
  }

  btnSpeakSingle.addEventListener("click", () => speak(captionSingle.textContent));

  document.querySelectorAll("[data-target]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const t = btn.getAttribute("data-target");
      const el = t === "blip" ? capBlip : capGit;
      speak(el.textContent);
    });
  });

  fetch("/api/models")
    .then((r) => r.json())
    .then(() => {})
    .catch(() => {});
})();
