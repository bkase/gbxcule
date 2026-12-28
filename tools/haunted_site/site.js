const $ = (selector) => document.querySelector(selector);
const panel = $("#panel");
const input = $("#rom");
const choose = $("#choose");
const download = $("#download");
const statusLine = $("#status");
const state = { busy: false, url: null };

function clearResult() {
  if (state.url) URL.revokeObjectURL(state.url);
  state.url = null;
  $("#stamp").textContent = "Awaiting ROM";
  download.removeAttribute("href");
  statusLine.textContent = "";
  panel.classList.remove("ready");
  choose.hidden = false;
  $(".done").hidden = $(".next").hidden = true;
  $(".privacy").hidden = false;
}

function dropText(title, info, button) {
  $("#drop-title").textContent = title;
  $("#drop-info").textContent = info;
  $("#browse").textContent = button;
}
const defaultLabel = [...$("#drop-title").childNodes];
function restoreLabel() {
  dropText("", "Original US ROM · 1 MiB", statusLine.textContent ? "Try again" : "Choose file");
  $("#drop-title").replaceChildren(...defaultLabel);
}

async function receive(files) {
  if (state.busy || !files.length) return;
  clearResult();
  state.busy = true;
  choose.disabled = true;
  panel.classList.add("busy");
  panel.setAttribute("aria-busy", "true");
  dropText("Patching…", "Verifying your ROM", "Working");
  try {
    if (files.length !== 1) throw new InputError("Choose just one unmodified US Red ROM.");
    const blob = await patchROM(files[0]);
    state.url = URL.createObjectURL(blob);
    download.href = state.url;
    $("#stamp").textContent = "ROM verified";
    choose.hidden = $(".privacy").hidden = true;
    $(".done").hidden = $(".next").hidden = false;
    panel.classList.add("ready");
    download.focus({ preventScroll: true });
  } catch (e) {
    statusLine.textContent =
      e instanceof InputError
        ? e.message
        : "We couldn’t verify the patched file. Reopen this page and try again.";
  } finally {
    state.busy = false;
    panel.removeAttribute("aria-busy");
    panel.classList.remove("busy");
    choose.disabled = false;
    restoreLabel();
    if (!state.url) choose.focus({ preventScroll: true });
    const feedback = state.url ? $(".next") : statusLine;
    if (panel.getBoundingClientRect().top < 0 || feedback.getBoundingClientRect().bottom > innerHeight) {
      panel.scrollIntoView({ block: "center" });
    }
  }
}

choose.addEventListener("click", () => input.click());
input.addEventListener("change", () => {
  receive(Array.from(input.files));
  input.value = "";
});
$("#reset").addEventListener("click", () => {
  clearResult();
  choose.focus({ preventScroll: true });
});
let depth = 0;
function dragDone() {
  depth = 0;
  document.body.classList.remove("dragging");
  if (!state.busy) restoreLabel();
}
document.addEventListener("dragenter", (e) => {
  if (!e.dataTransfer.types.includes("Files")) return;
  e.preventDefault();
  if (++depth !== 1 || state.busy) return;
  document.body.classList.add("dragging");
  dropText("Release file", "One original US ROM", "Drop here");
});
document.addEventListener("dragover", (e) => {
  if (!e.dataTransfer.types.includes("Files")) return;
  e.preventDefault();
  e.dataTransfer.dropEffect = state.busy ? "none" : "copy";
});
document.addEventListener("dragleave", () => {
  if (depth && --depth === 0) dragDone();
});
document.addEventListener("dragend", dragDone);
document.addEventListener("drop", (e) => {
  e.preventDefault();
  dragDone();
  receive(Array.from(e.dataTransfer.files));
});

const dialog = $("#cinema");
const film = dialog.querySelector("video");
film.addEventListener("error", () => {
  $(".film-error a").href = film.src;
  $(".film-error").hidden = false;
});
$(".watch").addEventListener("click", () => {
  if (!film.getAttribute("src")) {
    film.src = film.dataset.src;
    film.removeAttribute("data-src");
  }
  dialog.showModal();
  film.play().catch(() => {}); // Native controls remain available without autoplay.
});
$("#close").addEventListener("click", () => dialog.close());
dialog.addEventListener("click", (e) => {
  if (e.target === dialog) dialog.close();
});
dialog.addEventListener("close", () => film.pause());

showCartridge().catch((error) => console.warn("Using static cartridge", error.message));
