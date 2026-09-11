/**
 * J.A.R.V.I.S. Tactical Holographic Cursor System
 *
 * Replaces the generic OS mouse cursor with a custom, movie-authentic
 * Stark Industries HUD targeting reticle featuring zero-latency direct tracking,
 * smooth fluid lerp trailing ring, target-lock hover expansion, and click shockwaves.
 */

export function initJarvisCursor() {
  // Only activate on devices with a mouse/fine pointer
  if (!window.matchMedia("(hover: hover) and (pointer: fine)").matches) {
    return;
  }

  // Create cursor DOM hierarchy
  const cursorRoot = document.createElement("div");
  cursorRoot.id = "jarvis-cursor";
  cursorRoot.className = "jarvis-cursor-root";
  cursorRoot.setAttribute("aria-hidden", "true");

  cursorRoot.innerHTML = `
    <!-- Zero-latency central crosshair point -->
    <div class="cursor-dot" id="cursor-dot">
      <span class="dot-core"></span>
      <span class="crosshair-axis x-axis"></span>
      <span class="crosshair-axis y-axis"></span>
    </div>

    <!-- Smooth lerping holographic outer reticle -->
    <div class="cursor-reticle" id="cursor-reticle">
      <svg class="reticle-svg" viewBox="0 0 48 48">
        <!-- Outer dashed ring -->
        <circle cx="24" cy="24" r="19" class="reticle-ring-dashed" />
        <!-- Corner lock brackets -->
        <path d="M 12 18 L 12 12 L 18 12" class="reticle-bracket top-left" />
        <path d="M 36 18 L 36 12 L 30 12" class="reticle-bracket top-right" />
        <path d="M 12 30 L 12 36 L 18 36" class="reticle-bracket bottom-left" />
        <path d="M 36 30 L 36 36 L 30 36" class="reticle-bracket bottom-right" />
      </svg>
      <div class="reticle-target-tag">LOCK</div>
    </div>

    <!-- Click shockwave container -->
    <div class="cursor-shockwave" id="cursor-shockwave"></div>
  `;

  document.body.appendChild(cursorRoot);

  const dot = document.getElementById("cursor-dot")!;
  const reticle = document.getElementById("cursor-reticle")!;
  const shockwave = document.getElementById("cursor-shockwave")!;

  let targetX = -100;
  let targetY = -100;
  let currentX = -100;
  let currentY = -100;
  let isHovering = false;
  let isVisible = false;
  let isAnimating = false;

  function scheduleReticleAnimation() {
    if (!isAnimating && isVisible) {
      isAnimating = true;
      requestAnimationFrame(renderReticle);
    }
  }

  // 1. Direct instantaneous tracking for center dot (0ms input lag)
  window.addEventListener(
    "pointermove",
    (e) => {
      targetX = e.clientX;
      targetY = e.clientY;

      if (!isVisible) {
        isVisible = true;
        cursorRoot.classList.add("visible");
        currentX = targetX;
        currentY = targetY;
      }

      // Center dot follows finger/pointer immediately
      dot.style.transform = `translate3d(${targetX}px, ${targetY}px, 0)`;
      scheduleReticleAnimation();
    },
    { passive: true }
  );

  // 2. Smooth physical lerp trailing for outer reticle ring (Apple fluid spring style)
  function renderReticle() {
    if (!isVisible) {
      isAnimating = false;
      return;
    }

    const lerpSpeed = isHovering ? 0.28 : 0.18;
    const dx = targetX - currentX;
    const dy = targetY - currentY;

    // Put animation loop to sleep when mouse is stationary (0% CPU idle)
    if (Math.abs(dx) < 0.06 && Math.abs(dy) < 0.06) {
      currentX = targetX;
      currentY = targetY;
      reticle.style.transform = `translate3d(${currentX.toFixed(2)}px, ${currentY.toFixed(2)}px, 0)`;
      shockwave.style.transform = `translate3d(${targetX}px, ${targetY}px, 0)`;
      isAnimating = false;
      return;
    }

    currentX += dx * lerpSpeed;
    currentY += dy * lerpSpeed;

    reticle.style.transform = `translate3d(${currentX.toFixed(2)}px, ${currentY.toFixed(2)}px, 0)`;
    shockwave.style.transform = `translate3d(${targetX}px, ${targetY}px, 0)`;

    requestAnimationFrame(renderReticle);
  }

  // 3. Hover Target Lock detection
  function checkHoverTarget(el: Element | null) {
    if (!el) return false;
    return (
      el.matches?.(
        "button, a, input, textarea, select, [role='button'], .hud-dock-btn, .subsystem-pill, #menu-dropdown button"
      ) ||
      el.closest?.(
        "button, a, input, textarea, select, [role='button'], .hud-dock-btn, .subsystem-pill, #menu-dropdown button"
      ) !== null
    );
  }

  document.addEventListener(
    "pointerover",
    (e) => {
      const target = e.target as Element;
      if (checkHoverTarget(target)) {
        isHovering = true;
        cursorRoot.classList.add("cursor-hover");
      }
    },
    { passive: true }
  );

  document.addEventListener(
    "pointerout",
    (e) => {
      const target = e.target as Element;
      if (checkHoverTarget(target)) {
        isHovering = false;
        cursorRoot.classList.remove("cursor-hover");
      }
    },
    { passive: true }
  );

  // 4. Click shockwave pulse
  window.addEventListener("pointerdown", () => {
    cursorRoot.classList.add("cursor-active");
    shockwave.classList.remove("pulse");
    // Trigger DOM reflow to restart animation reliably
    void shockwave.offsetWidth;
    shockwave.classList.add("pulse");
    scheduleReticleAnimation();
  });

  window.addEventListener("pointerup", () => {
    cursorRoot.classList.remove("cursor-active");
  });

  // 5. Hide cursor when leaving viewport
  document.addEventListener("mouseleave", () => {
    isVisible = false;
    cursorRoot.classList.remove("visible");
  });

  document.addEventListener("mouseenter", () => {
    isVisible = true;
    cursorRoot.classList.add("visible");
    scheduleReticleAnimation();
  });
}
