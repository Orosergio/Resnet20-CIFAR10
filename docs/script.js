document.addEventListener("DOMContentLoaded", () => {
  const palette = [
    "#174a7c",
    "#2e86ab",
    "#f2b84b",
    "#f6df9f",
    "#d94848",
    "#22945f",
    "#18212b",
    "#9ad5ca",
  ];

  function fillPixelGrid(id, offset = 0) {
    const grid = document.getElementById(id);
    if (!grid) return;

    grid.innerHTML = "";
    for (let index = 0; index < 64; index += 1) {
      const cell = document.createElement("i");
      const row = Math.floor(index / 8);
      const col = index % 8;
      const colorIndex = Math.abs((row * 2 + col + offset + Math.floor(Math.sin(index) * 3)) % palette.length);
      cell.style.background = palette[colorIndex];
      cell.style.setProperty("--d", index);
      grid.appendChild(cell);
    }
  }

  fillPixelGrid("heroPixelGrid", 1);
  fillPixelGrid("forwardPixelGrid", 4);

  const revealTargets = document.querySelectorAll(
    ".section, .network-card, .flow-card, .arch-stage, .loop-node, .formula-card, .impact-grid article"
  );

  const observer = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) entry.target.classList.add("is-visible");
      });
    },
    { threshold: 0.14 }
  );

  revealTargets.forEach((item) => observer.observe(item));

  const hasGsap = Boolean(window.gsap);
  if (hasGsap && window.ScrollTrigger) {
    gsap.registerPlugin(ScrollTrigger);
  }

  function animateHero() {
    const track = document.querySelector(".pipeline-track");
    const packet = document.querySelector(".data-packet");
    const beam = document.querySelector(".pipeline-beam");
    const stages = document.querySelectorAll("[data-pipeline-stage]");
    const bars = document.querySelectorAll(".mini-bars span");
    const prediction = document.querySelector("[data-prediction]");

    if (!hasGsap || !track || !packet) return;

    const distance = () => Math.max(0, track.clientWidth - packet.clientWidth);
    const timeline = gsap.timeline({ defaults: { ease: "power2.out" } });
    timeline
      .set(packet, { x: 0, opacity: 1, scale: 1 })
      .set(bars, { scaleY: 0, transformOrigin: "bottom" })
      .set(stages, { y: 10, opacity: 0.45 })
      .to(beam, { scaleX: 1, duration: 1.2 }, 0)
      .to(packet, { x: distance, duration: 2.2, ease: "power1.inOut" }, 0.05)
      .to(stages, { y: 0, opacity: 1, stagger: 0.22, duration: 0.45 }, 0.2)
      .fromTo(prediction, { y: 14, opacity: 0.35 }, { y: 0, opacity: 1, duration: 0.6 }, 1.7)
      .to(bars, { scaleY: 1, stagger: 0.055, duration: 0.42, ease: "back.out(1.7)" }, 1.9);
  }

  document.getElementById("playHero")?.addEventListener("click", animateHero);

  const stepText = [
    "<strong>x</strong> is the input feature map entering the block.",
    "<strong>F(x)</strong> is the learned residual transformation: conv, normalization, activation, then conv again.",
    "The <strong>shortcut</strong> carries x forward directly, preserving signal through depth.",
    "The block outputs <strong>F(x) + x</strong>. The model can learn corrections while keeping useful identity information.",
  ];

  const diagram = document.querySelector(".residual-diagram");
  const stepCopy = document.getElementById("stepCopy");
  const stepButtons = document.querySelectorAll(".step-button[data-step]");

  function updateResidualStep(step) {
    if (!diagram || !stepCopy) return;
    diagram.dataset.step = String(step);
    stepCopy.innerHTML = stepText[step];
    stepButtons.forEach((button) => {
      button.classList.toggle("active", Number(button.dataset.step) === step);
    });
  }

  stepButtons.forEach((button) => {
    button.addEventListener("click", () => updateResidualStep(Number(button.dataset.step)));
  });

  function animateResidualBlock() {
    if (!hasGsap || !diagram) {
      [0, 1, 2, 3].forEach((step, index) => setTimeout(() => updateResidualStep(step), index * 650));
      return;
    }

    const mainRoute = diagram.querySelector(".main-route");
    const skipRoute = diagram.querySelector(".skip-route");
    const mainToken = diagram.querySelector(".main-token");
    const skipToken = diagram.querySelector(".skip-token");
    const ops = diagram.querySelectorAll(".op");
    const addNode = diagram.querySelector(".add-node");
    const output = diagram.querySelector(".output");

    const mainDistance = () => Math.max(120, diagram.clientWidth - 330);
    const skipDistance = () => Math.max(120, diagram.clientWidth - 330);

    const timeline = gsap.timeline({ defaults: { ease: "power2.out" } });
    timeline
      .call(() => updateResidualStep(0))
      .set([mainToken, skipToken], { x: 0, y: 0, opacity: 0, scale: 0.9 })
      .set([mainRoute, skipRoute], { strokeDashoffset: 820 })
      .to(mainRoute, { strokeDashoffset: 0, duration: 0.75 }, 0.05)
      .to(mainToken, { opacity: 1, duration: 0.1 }, 0.1)
      .to(mainToken, { x: mainDistance, duration: 1.15, ease: "power1.inOut" }, 0.18)
      .call(() => updateResidualStep(1), null, 0.42)
      .fromTo(ops, { y: 12, opacity: 0.55 }, { y: 0, opacity: 1, stagger: 0.1, duration: 0.35 }, 0.45)
      .to(skipRoute, { strokeDashoffset: 0, duration: 0.85 }, 0.9)
      .to(skipToken, { opacity: 1, duration: 0.1 }, 0.95)
      .to(skipToken, {
        keyframes: [
          { x: skipDistance() * 0.18, y: -132, duration: 0.35 },
          { x: skipDistance() * 0.72, y: -132, duration: 0.55 },
          { x: skipDistance(), y: -10, duration: 0.42 },
        ],
        ease: "power1.inOut",
      }, 1)
      .call(() => updateResidualStep(2), null, 1.15)
      .call(() => updateResidualStep(3), null, 2.05)
      .to(addNode, { scale: 1.18, duration: 0.18, yoyo: true, repeat: 1 }, 2.05)
      .to(output, { scale: 1.08, duration: 0.2, yoyo: true, repeat: 1 }, 2.22)
      .to([mainToken, skipToken], { opacity: 0, duration: 0.28 }, 2.35);
  }

  document.getElementById("playBlock")?.addEventListener("click", animateResidualBlock);

  const compareBoard = document.getElementById("compareBoard");
  document.querySelectorAll("[data-compare-mode]").forEach((button) => {
    button.addEventListener("click", () => {
      const mode = button.dataset.compareMode;
      compareBoard?.classList.toggle("compare-mode-plain", mode === "plain");
      compareBoard?.classList.toggle("compare-mode-resnet", mode === "resnet");
      document.querySelectorAll("[data-compare-mode]").forEach((item) => {
        item.classList.toggle("active", item === button);
      });
    });
  });

  const architectureDetails = {
    input: ["Input image", "CIFAR-10 provides 32x32 RGB images. The model keeps the small-image design from the paper."],
    conv: ["Initial 3x3 convolution", "The first convolution maps RGB pixels to 16 feature maps while keeping spatial size 32x32."],
    stage1: ["Stage 1: 32x32x16", "Three residual blocks refine low-level features without changing spatial resolution."],
    stage2: ["Stage 2: 16x16x32", "The first block downsamples with stride 2 and increases filters from 16 to 32."],
    stage3: ["Stage 3: 8x8x64", "The final residual stage builds compact high-level features with 64 filters."],
    pool: ["Global average pooling", "Each of the 64 feature maps is averaged to one value, reducing the representation to 64 numbers."],
    linear: ["10-class classifier", "A linear layer converts 64 values into logits for the ten CIFAR-10 classes."],
  };

  const detail = document.getElementById("architectureDetail");
  document.querySelectorAll("[data-stage]").forEach((stage) => {
    stage.addEventListener("click", () => {
      const [title, copy] = architectureDetails[stage.dataset.stage];
      if (detail) detail.innerHTML = `<strong>${title}</strong><p>${copy}</p>`;
      document.querySelectorAll("[data-stage]").forEach((item) => item.classList.toggle("active", item === stage));
      if (hasGsap) gsap.fromTo(detail, { y: 10, opacity: 0.35 }, { y: 0, opacity: 1, duration: 0.35 });
    });
  });

  function animateForwardPass() {
    const board = document.querySelector(".forward-board");
    const token = document.querySelector(".sample-token");
    const columns = document.querySelectorAll(".feature-column, .logit-panel");
    const bars = document.querySelectorAll(".class-row b");

    if (!hasGsap || !board || !token) return;

    const distance = () => Math.max(180, board.clientWidth - 150);
    gsap.timeline({ defaults: { ease: "power2.out" } })
      .set(token, { x: 0, y: 0, opacity: 1, scale: 1 })
      .set(bars, { scaleX: 0, transformOrigin: "left" })
      .to(columns, { scale: 0.98, opacity: 0.72, duration: 0.2 }, 0)
      .to(token, { x: distance, duration: 2.25, ease: "power1.inOut" }, 0.1)
      .to(columns, { scale: 1, opacity: 1, stagger: 0.22, duration: 0.35 }, 0.25)
      .to(bars, { scaleX: 1, stagger: 0.09, duration: 0.42 }, 1.7)
      .to(token, { opacity: 0, scale: 0.4, duration: 0.25 }, 2.35);
  }

  document.getElementById("playForward")?.addEventListener("click", animateForwardPass);

  function animateTrainingLoop() {
    const nodes = document.querySelectorAll("[data-train-node]");
    if (!hasGsap || nodes.length === 0) return;

    gsap.timeline({ defaults: { ease: "power2.out" } })
      .to(nodes, { scale: 0.96, opacity: 0.55, duration: 0.15 })
      .to(nodes, {
        scale: 1.05,
        opacity: 1,
        stagger: 0.22,
        duration: 0.28,
        boxShadow: "0 0 0 8px rgba(36, 84, 214, 0.12)",
      })
      .to(nodes, { scale: 1, boxShadow: "0 24px 70px rgba(18, 27, 42, 0.14)", duration: 0.25 });
  }

  document.getElementById("playTraining")?.addEventListener("click", animateTrainingLoop);

  if (hasGsap && window.ScrollTrigger) {
    gsap.utils.toArray("[data-section]").forEach((section) => {
      gsap.fromTo(
        section.querySelectorAll(".section-heading, .network-card, .formula-card, .flow-card, .arch-stage, .forward-board, .training-loop, .impact-grid article"),
        { y: 22, opacity: 0 },
        {
          y: 0,
          opacity: 1,
          duration: 0.7,
          stagger: 0.08,
          scrollTrigger: { trigger: section, start: "top 72%" },
        }
      );
    });

    gsap.to(".signal-lane:not(.deep-lane) .signal-dot", {
      x: (_index, target) => target.parentElement.clientWidth - 24,
      duration: 2.1,
      repeat: -1,
      yoyo: true,
      ease: "power1.inOut",
    });

    gsap.to(".deep-lane .signal-dot", {
      x: (_index, target) => target.parentElement.clientWidth - 24,
      scale: 0.35,
      opacity: 0.32,
      duration: 2.5,
      repeat: -1,
      yoyo: true,
      ease: "power1.inOut",
    });

    ScrollTrigger.create({
      trigger: "#overview",
      start: "top 45%",
      once: true,
      onEnter: animateHero,
    });
  }
});
