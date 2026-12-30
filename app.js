/* =====================================================================
   OHMIES — MOTION & INTERACTION ENGINE
   Zero scroll-hijacking. Zero horizontal pinning. Full reduced-motion safety.
   ===================================================================== */

const OHMIES_REPO_URL = "https://github.com/spdly-studios/ohmies";

(function () {
  "use strict";

  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  // Wire GitHub links safely
  document.querySelectorAll("[data-repo-link]").forEach((el) => {
    if (OHMIES_REPO_URL) {
      el.setAttribute("href", OHMIES_REPO_URL);
      el.setAttribute("target", "_blank");
      el.setAttribute("rel", "noopener noreferrer");
      if (el.textContent.includes("GitHub")) {
        el.textContent = "GitHub Source";
      }
    }
  });

  // Manual Chaos <-> Ohmies Clean SVG toggle
  const btnChaos = document.getElementById("btn-chaos");
  const btnClean = document.getElementById("btn-clean");
  const layerChaos = document.getElementById("layer-chaos");
  const layerClean = document.getElementById("layer-clean");
  const messStatus = document.getElementById("mess-status");

  function setMessMode(clean) {
    if (!layerChaos || !layerClean || !btnChaos || !btnClean) return;
    btnChaos.classList.toggle("is-active", !clean);
    btnClean.classList.toggle("is-active", clean);
    layerChaos.style.transition = "opacity 0.3s ease";
    layerClean.style.transition = "opacity 0.3s ease";
    layerChaos.style.opacity = clean ? "0" : "1";
    layerClean.style.opacity = clean ? "1" : "0";
    if (messStatus) {
      messStatus.textContent = clean ? "STATE: OHMIES 100% ROUTED" : "STATE: MANUAL CHAOS";
      messStatus.style.color = clean ? "#34D399" : "#F8586A";
    }
  }
  btnChaos?.addEventListener("click", () => setMessMode(false));
  btnClean?.addEventListener("click", () => setMessMode(true));

  // Software Screenshot Tabs + Lightbox
  const softTabs = Array.from(document.querySelectorAll(".soft-tab"));
  const softImg = document.getElementById("soft-img");
  const softCap = document.getElementById("soft-cap");
  const softFrame = document.getElementById("soft-frame");
  const lightbox = document.getElementById("lightbox");
  const lightboxImg = document.getElementById("lightbox-img");
  const lightboxClose = document.getElementById("lightbox-close");

  softTabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      softTabs.forEach((t) => {
        t.classList.remove("is-active");
        t.setAttribute("aria-selected", "false");
      });
      tab.classList.add("is-active");
      tab.setAttribute("aria-selected", "true");
      if (softImg) {
        softImg.src = tab.dataset.img;
        softImg.alt = tab.dataset.alt || "";
      }
      if (softCap) softCap.textContent = tab.dataset.cap || "";
    });
  });

  function openLightbox() {
    if (!lightbox || !lightboxImg || !softImg) return;
    lightboxImg.src = softImg.src;
    lightboxImg.alt = softImg.alt;
    lightbox.hidden = false;
    lightboxClose?.focus();
  }
  function closeLightbox() {
    if (lightbox) lightbox.hidden = true;
  }
  softFrame?.addEventListener("click", openLightbox);
  softFrame?.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      openLightbox();
    }
  });
  lightboxClose?.addEventListener("click", closeLightbox);
  lightbox?.addEventListener("click", (e) => {
    if (e.target === lightbox) closeLightbox();
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && lightbox && !lightbox.hidden) closeLightbox();
  });

  // Copy install command
  const copyBtn = document.getElementById("copy-install");
  const installCmd = document.getElementById("install-cmd");
  copyBtn?.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(installCmd.textContent.trim());
      copyBtn.textContent = "COPIED";
      setTimeout(() => (copyBtn.textContent = "Copy"), 1800);
    } catch {
      copyBtn.textContent = "SELECT & CTRL+C";
      setTimeout(() => (copyBtn.textContent = "Copy"), 2000);
    }
  });

  function applyInstantMetrics() {
    document.querySelectorAll(".bar-fill").forEach((bar) => {
      bar.style.width = `${bar.dataset.width || 0}%`;
    });
  }

  if (reduced || typeof window.gsap === "undefined") {
    applyInstantMetrics();
    return;
  }

  // Smooth non-blocking GSAP choreography (NO pinning, NO horizontal scroll hijack!)
  const gsap = window.gsap;
  const ScrollTrigger = window.ScrollTrigger;
  gsap.registerPlugin(ScrollTrigger);

  gsap.from(".hero-kicker", { y: 18, opacity: 0, duration: 0.4, ease: "power3.out" });
  gsap.from(".hero-title", { y: 36, opacity: 0, duration: 0.58, delay: 0.08, ease: "power3.out" });
  gsap.from(".hero-copy, .hero-actions", { y: 20, opacity: 0, duration: 0.48, delay: 0.18, stagger: 0.08, ease: "power3.out" });
  gsap.from(".hero-logo-img", { scale: 0.9, opacity: 0, duration: 0.7, delay: 0.12, ease: "power3.out" });

  document.querySelectorAll(".hero-trace").forEach((path, idx) => {
    const len = path.getTotalLength ? path.getTotalLength() : 900;
    gsap.set(path, { strokeDasharray: len, strokeDashoffset: len });
    gsap.to(path, { strokeDashoffset: 0, duration: 1.4, delay: 0.2 + idx * 0.16, ease: "power2.inOut" });
  });

  gsap.from(".problem-list li", {
    x: -24,
    opacity: 0,
    stagger: 0.08,
    duration: 0.48,
    ease: "power2.out",
    scrollTrigger: { trigger: ".problem-list", start: "top 82%", once: true },
  });

  ScrollTrigger.create({
    trigger: ".mess-stage",
    start: "top 60%",
    once: true,
    onEnter: () => setTimeout(() => setMessMode(true), 600),
  });

  gsap.from(".cap-panel", {
    y: 26,
    opacity: 0,
    stagger: 0.06,
    duration: 0.45,
    ease: "power2.out",
    scrollTrigger: { trigger: ".cap-grid", start: "top 84%", once: true },
  });

  document.querySelectorAll(".bar-fill").forEach((bar) => {
    gsap.to(bar, {
      width: `${Number(bar.dataset.width || 0)}%`,
      duration: 1.0,
      ease: "power3.out",
      scrollTrigger: { trigger: ".bench-bars", start: "top 84%", once: true },
    });
  });

  document.querySelectorAll(".counter").forEach((el) => {
    const target = Number(el.dataset.target || 0);
    const dec = Number(el.dataset.dec || 0);
    const obj = { val: 0 };
    ScrollTrigger.create({
      trigger: ".perf-hero-stats",
      start: "top 84%",
      once: true,
      onEnter: () => {
        gsap.to(obj, {
          val: target,
          duration: 1.15,
          ease: "power2.out",
          onUpdate: () => { el.textContent = obj.val.toFixed(dec); },
        });
      },
    });
  });

  gsap.from(".soft-frame", {
    y: 30,
    opacity: 0,
    duration: 0.55,
    ease: "power3.out",
    scrollTrigger: { trigger: ".soft-frame", start: "top 86%", once: true },
  });
})();
