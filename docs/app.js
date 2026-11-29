// The race explorer: picking a season or a race redraws the open race and the four model cards.
import { key, pageSlots, raceSlots } from "./render.js";

// The hero loop: the poster paints first; the sources attach once the page has loaded, never under reduced
// motion or Save-Data. It fades in once it plays, and pauses off screen or when the visitor pauses it.
const video = document.querySelector("[data-hero-video]");
const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
const still = reduced || navigator.connection?.saveData;
if (video && !still) {
  const pause = document.querySelector("[data-hero-pause]");
  let paused = false, onScreen = true;
  const sync = () => (onScreen && !paused ? video.play().catch(() => {}) : video.pause());
  video.addEventListener("playing", () => video.classList.add("is-playing"), { once: true });
  pause.addEventListener("click", () => {
    paused = !paused;
    pause.setAttribute("aria-pressed", String(paused));
    pause.setAttribute("aria-label", paused ? "Play the background video" : "Pause the background video");
    sync();
  });
  const start = () => {
    for (const s of video.querySelectorAll("source[data-src]")) s.src = s.dataset.src;
    video.load();
    pause.hidden = false;
    new IntersectionObserver(([e]) => { onScreen = e.isIntersecting; sync(); }).observe(video);
  };
  if (document.readyState === "complete") start(); else addEventListener("load", start, { once: true });
}

const D = window.F1;
const fill = (slots) => {
  for (const [name, html] of Object.entries(slots)) {
    for (const el of document.querySelectorAll(`[data-rp="${name}"]`)) el.innerHTML = html;
  }
};

function pick(race, focusRow = false) {
  fill(raceSlots(D, race));
  if (focusRow) document.querySelector(`[data-rp="rows"] [data-key="${key(race)}"]`)?.focus();
}

// A new season comes in: the list rows rise and fade in one after another, the open race with them
function pickSeason(season) {
  const races = D.races.filter((r) => r.season === season);
  if (!races.length) return;
  pick(races.at(-1));
  if (reduced) return;
  const rows = document.querySelector('[data-rp="rows"]')?.children ?? [];
  const open = document.querySelector('[data-rp="open"]')?.children ?? [];
  [...rows].forEach((el, i) => rise(el, Math.min(i, 12) * 30));
  [...open].forEach((el, i) => rise(el, 80 + i * 40));
}
const rise = (el, delay) => el.animate([{ opacity: 0, translate: "0 10px" }, { opacity: 1, translate: "0 0" }],
  { duration: 450, delay, easing: "cubic-bezier(.22, 1, .36, 1)", fill: "backwards" });

if (D) {
  fill(pageSlots(D));
  pick(D.races.at(-1));

  for (const name of ["seasons", "seasons-phone"]) {
    document.querySelector(`[data-rp="${name}"]`)?.addEventListener("click", (e) => {
      const b = e.target.closest("[data-season]");
      if (b) pickSeason(+b.dataset.season);
    });
  }
  const list = document.querySelector('[data-rp="rows"]');
  const choose = (row) => {
    const race = D.races.find((r) => key(r) === row.dataset.key);
    if (race) pick(race, true);
  };
  list?.addEventListener("click", (e) => { const row = e.target.closest("[data-key]"); if (row) choose(row); });
  list?.addEventListener("keydown", (e) => {
    const row = e.target.closest("[data-key]");
    if (!row) return;
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); choose(row); }
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      (e.key === "ArrowDown" ? row.nextElementSibling : row.previousElementSibling)?.focus();
    }
  });
}
