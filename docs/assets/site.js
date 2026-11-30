const byId = id => document.getElementById(id);
const base = document.body.dataset.base;
const jsonCache = new Map();
const policyLabels = {analytic: "Analytic IK", "clone-small": "IK clone · 48 demos", "clone-full": "IK clone · 6,000 demos"};
const ink = {background: "#111f23", grid: "#2c4143", quiet: "#9fb5b4", mint: "#82edba", amber: "#f5bc7b", grey: "#a5b8c1"};
const number = new Intl.NumberFormat("en-US");
const seconds = value => value.toFixed(2) + " s";

function setText(id, value) {
  byId(id).textContent = value;
}

function getData(file) {
  if (!jsonCache.has(file)) {
    const request = fetch(base + "data/" + file)
      .then(response => {
        if (!response.ok) throw new Error("HTTP " + response.status + " for " + file);
        return response.json();
      })
      .catch(error => {
        jsonCache.delete(file);
        throw error;
      });
    jsonCache.set(file, request);
  }
  return jsonCache.get(file);
}

function displayError(error) {
  console.error(error);
  const message = byId("page-error");
  message.hidden = false;
  message.textContent = "The measurement files could not be loaded. Reload the page to try again.";
}

function totalRollouts(bench) {
  return bench.groups.reduce((count, group) => count + group.runs, 0);
}

function choices(select, options, selected) {
  select.replaceChildren(...options.map(([value, label]) => new Option(label, value)));
  if (selected !== undefined) select.value = selected;
  select.disabled = false;
}

function appendRows(id, rows) {
  const list = byId(id);
  list.replaceChildren(...rows.map(values => {
    const row = document.createElement("tr");
    for (const [index, value] of values.entries()) {
      const cell = document.createElement(index === 0 ? "th" : "td");
      if (index === 0) cell.scope = "row";
      cell.textContent = value;
      row.append(cell);
    }
    return row;
  }));
}

function bindPlot(canvas, draw) {
  const context = canvas.getContext("2d");
  const render = () => {
    const box = canvas.getBoundingClientRect();
    if (box.width < 2 || box.height < 2) return;
    const dpr = Math.min(window.devicePixelRatio, 2.5);
    const pixels = [Math.round(box.width * dpr), Math.round(box.height * dpr)];
    if (canvas.width !== pixels[0]) canvas.width = pixels[0];
    if (canvas.height !== pixels[1]) canvas.height = pixels[1];
    context.setTransform(dpr, 0, 0, dpr, 0, 0);
    draw(context, box.width, box.height);
  };
  new ResizeObserver(render).observe(canvas);
  render();
  return render;
}

function polyline(ctx, points, color, width) {
  if (points.length < 2) return;
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.beginPath();
  ctx.moveTo(...points[0]);
  for (const point of points.slice(1)) ctx.lineTo(...point);
  ctx.stroke();
}

function disk(ctx, x, y, radius, fill, stroke) {
  ctx.beginPath();
  ctx.arc(x, y, radius, 0, Math.PI * 2);
  if (fill) {
    ctx.fillStyle = fill;
    ctx.fill();
  }
  if (stroke) {
    ctx.strokeStyle = stroke;
    ctx.lineWidth = 1.35;
    ctx.stroke();
  }
}

function stageCoordinates(width, height, compact = false) {
  const scale = Math.min((width - 18) / .94, (height - (compact ? 11 : 34)) / .51);
  const yOrigin = (height + .23 * scale) / 2;
  return {scale, map: (x, y) => [width / 2 + scale * x, yOrigin - scale * y]};
}

function grid(ctx, width, height, map, color, gap = .05) {
  ctx.fillStyle = ink.background;
  ctx.fillRect(0, 0, width, height);
  ctx.beginPath();
  ctx.strokeStyle = color;
  ctx.lineWidth = 1;
  const [ox, oy] = map(0, 0);
  const shift = map(gap, 0)[0] - ox;
  for (let x = ox % shift; x < width; x += shift) {
    ctx.moveTo(Math.round(x) + .5, 0);
    ctx.lineTo(Math.round(x) + .5, height);
  }
  for (let y = oy % shift; y < height; y += shift) {
    ctx.moveTo(0, Math.round(y) + .5);
    ctx.lineTo(width, Math.round(y) + .5);
  }
  ctx.stroke();
}

function drawMotion(ctx, width, height, bench, scenario, trial, frame, compact = false) {
  const {map, scale} = stageCoordinates(width, height, compact);
  grid(ctx, width, height, map, "#243739");
  if (!trial) return;
  const colors = [ink.mint, ink.amber];
  const row = trial.trace[frame] || trial.trace[0];
  for (const [arm, color] of colors.entries()) {
    const offset = arm * 6;
    const basePosition = map(scenario.half_spacing * (arm === 0 ? -1 : 1), bench.base_y_m);
    const elbow = map(row[offset], row[offset + 1]);
    const tip = map(row[offset + 2], row[offset + 3]);
    const puck = map(row[offset + 4], row[offset + 5]);
    const goal = map(...trial.goals[arm]);

    ctx.setLineDash([3, 4]);
    disk(ctx, ...goal, bench.success_limit_mm / 1000 * scale, color + "17", color);
    ctx.setLineDash([]);
    disk(ctx, ...goal, 2, color, null);

    const path = trial.trace.slice(0, frame + 1).map(sample => map(sample[offset + 4], sample[offset + 5]));
    polyline(ctx, path, color + "78", compact ? 1.2 : 1.8);
    polyline(ctx, [basePosition, elbow, tip], "#07171a", compact ? 7 : 16);
    polyline(ctx, [basePosition, elbow, tip], color + "ce", compact ? 4 : 9);
    disk(ctx, ...basePosition, compact ? 7 : 14, "#19292b", color);
    disk(ctx, ...basePosition, compact ? 2 : 3, color, null);
    disk(ctx, ...elbow, compact ? 4 : 7, "#183135", color);
    disk(ctx, ...tip, Math.max(4, bench.tip_radius_m * scale), "#244341", color);
    disk(ctx, ...puck, Math.max(5, bench.puck_radius_m * scale), color, "#23322c");
    if (!compact) {
      ctx.fillStyle = color;
      ctx.font = "10px ui-monospace, monospace";
      ctx.textAlign = "center";
      ctx.fillText(arm === 0 ? "L" : "R", basePosition[0], basePosition[1] + 27);
    }
  }

  if (!compact) {
    const scaleY = height - 17;
    const line = 0.10 * scale;
    polyline(ctx, [[15, scaleY], [15 + line, scaleY]], ink.quiet, 1.3);
    ctx.fillStyle = ink.quiet;
    ctx.font = "9px ui-monospace, monospace";
    ctx.textAlign = "left";
    ctx.fillText("100 mm", 15, scaleY - 6);
  }
}

function drawTrace(ctx, width, height, points, visible, cursor = null, compact = false) {
  const left = compact ? 15 : 49;
  const right = width - (compact ? 15 : 18);
  const highY = compact ? 13 : 16;
  const lowY = height - (compact ? 13 : 28);
  ctx.fillStyle = ink.background;
  ctx.fillRect(0, 0, width, height);
  if (points.length < 2) return;
  const times = points.map(point => point[0]);
  const values = points.flatMap(point => point.slice(1));
  const min = Math.min(...values);
  const max = Math.max(...values);
  const step = (max - min) / 4 || 1;
  const yMin = min - step * .25;
  const yMax = max + step * .25;
  const mapX = value => left + (right - left) * value / times.at(-1);
  const mapY = value => lowY - (lowY - highY) * (value - yMin) / (yMax - yMin);
  const colors = [ink.mint, ink.grey, ink.amber];
  ctx.font = (compact ? 8 : 10) + "px ui-monospace, monospace";
  ctx.fillStyle = ink.quiet;
  ctx.textAlign = "right";
  for (let i = 0; i <= 4; i++) {
    const value = min + step * i;
    const y = mapY(value);
    polyline(ctx, [[left, y], [right, y]], ink.grid, 1);
    if (!compact) ctx.fillText(Math.round(value) + "°", left - 8, y + 3);
  }
  ctx.textAlign = "center";
  const tickSeconds = compact ? 5 : 2;
  for (let time = 0; time <= times.at(-1); time += tickSeconds) {
    const x = mapX(time);
    polyline(ctx, [[x, highY], [x, lowY]], ink.grid, 1);
    if (!compact) ctx.fillText(time + "s", x, lowY + 17);
  }
  for (const axis of [1, 2, 0]) {
    if (!visible[axis]) continue;
    polyline(ctx, points.map(point => [mapX(point[0]), mapY(point[axis + 1])]),
      colors[axis] + (axis === 1 ? "b8" : "f5"), compact ? 1.5 : 2);
  }
  if (cursor !== null) {
    const sample = points[cursor];
    const x = mapX(sample[0]);
    ctx.setLineDash([3, 4]);
    polyline(ctx, [[x, highY], [x, lowY]], "#c8d5d2", 1);
    ctx.setLineDash([]);
    for (const [axis, color] of colors.entries()) {
      if (visible[axis]) disk(ctx, x, mapY(sample[axis + 1]), 3.5, color, "#152529");
    }
  }
}

async function home() {
  const [bench, release, fit, trials, traces] = await Promise.all([
    getData("benchmark.json"), getData("release.json"), getData("identification.json"),
    getData("runs/nominal-clone-full.json"), getData("response-traces.json")
  ]);
  setText("rollout-count", number.format(totalRollouts(bench)));
  setText("hardware-frames", number.format(release.audit.by_embodiment["aloha-static"].row_count));
  setText("held-out-rmse", fit.model_rmse_deg.toFixed(2) + "°");
  const trial = trials.find(item => item.success) || trials[0];
  const scenario = bench.scenarios.nominal;
  const heroCanvas = byId("hero-motion");
  const frame = Math.round(trial.trace.length * .53);
  bindPlot(heroCanvas, (ctx, w, h) => drawMotion(ctx, w, h, bench, scenario, trial, frame));
  bindPlot(byId("motion-thumb"), (ctx, w, h) => drawMotion(ctx, w, h, bench, scenario, trial, frame, true));
  bindPlot(byId("response-thumb"), (ctx, w, h) => {
    drawTrace(ctx, w, h, traces[String(fit.test_episodes[0])][1].points, [true, true, true], null, true);
  });
  setText("hero-sample", "Seed " + trial.seed + " · " + seconds(frame * bench.replay_dt));
}

function drawWorkspace(ctx, w, h, bench, spacing) {
  const {map, scale} = stageCoordinates(w, h);
  grid(ctx, w, h, map, "#263b3c");
  const max = bench.links_m[0] + bench.links_m[1] - .003;
  const bases = [-spacing / 2, spacing / 2];
  const reachable = (x, y, bx) => {
    const radius = Math.hypot(x - bx, y - bench.base_y_m);
    return radius >= .045 && radius <= max;
  };
  let count = 0;
  for (let row = 0; row <= 40; row++) {
    const y = .02 + row * .01;
    for (let col = 0; col <= 84; col++) {
      const x = -.42 + col * .01;
      const left = reachable(x, y, bases[0]);
      const right = reachable(x, y, bases[1]);
      if (left && right) count++;
      if (!left && !right) continue;
      const [px, py] = map(x, y);
      const edge = Math.max(1.2, scale * .0074);
      ctx.fillStyle = left && right ? "#93e18c" : (left ? "#3e7163" : "#896955");
      ctx.fillRect(px - edge / 2, py - edge / 2, edge, edge);
    }
  }
  for (const [index, x] of bases.entries()) {
    disk(ctx, ...map(x, bench.base_y_m), 7, ink.background, index === 0 ? ink.mint : ink.amber);
  }
  setText("reach-result", number.format(count) + " of 3,485 sampled points are reachable by both tools.");
}

async function benchmark() {
  const bench = await getData("benchmark.json");
  const [condition, policy, seed, play, time] = ["condition", "policy", "seed", "play", "time"].map(byId);
  choices(condition, Object.entries(bench.scenarios).map(([key, scene]) => [key, scene.label]));
  choices(policy, Object.entries(policyLabels), "clone-full");
  const preferredTrial = bench.episodes["nominal/clone-full"].find(item => item.success);
  choices(seed, bench.seeds.map(value => [String(value), "Seed " + value]), String(preferredTrial?.seed ?? bench.seeds[0]));
  setText("rollout-count", number.format(totalRollouts(bench)));
  setText("checkpoint-count", "2 + 1");
  setText("success-radius", bench.success_limit_mm + " mm");
  setText("sim-meta", "MuJoCo " + bench.mujoco + " · 25 Hz replay");
  appendRows("benchmark-rows", bench.groups.map(group => [
    bench.scenarios[group.scenario].label, policyLabels[group.policy],
    group.successes + "/" + group.runs,
    group.success_ci95.map(v => Math.round(v * 100) + "%").join(" to "),
    group.median_worst_error_mm.toFixed(1) + " mm"
  ]));

  let trial = null, scene = bench.scenarios.nominal, frame = 0, animation = 0, selection = 0;
  const draw = bindPlot(byId("motion"), (ctx, w, h) => drawMotion(ctx, w, h, bench, scene, trial, frame));
  const stop = () => {
    cancelAnimationFrame(animation);
    animation = 0;
    play.textContent = "Play";
  };
  const scrub = nextFrame => {
    frame = Math.min(trial.trace.length - 1, Math.max(0, nextFrame));
    time.value = String(frame);
    const stamp = seconds(frame * bench.replay_dt);
    time.setAttribute("aria-valuetext", stamp);
    setText("time-label", stamp);
    draw();
  };

  async function loadTrial() {
    stop();
    const selected = ++selection;
    const selectedCondition = condition.value;
    const selectedPolicy = policy.value;
    const selectedSeed = Number(seed.value);
    play.disabled = true;
    time.disabled = true;
    setText("outcome", "Loading trial");
    try {
      const trials = await getData("runs/" + selectedCondition + "-" + selectedPolicy + ".json");
      if (selected !== selection) return;
      trial = trials.find(item => item.seed === selectedSeed);
      scene = bench.scenarios[selectedCondition];
      time.max = String(trial.trace.length - 1);
      scrub(0);
      const outcome = byId("outcome");
      outcome.textContent = trial.success ? "Both disks reached target" :
        (trial.outcome === "no-contact" ? "Failed · contact missing" : "Failed · target tolerance");
      outcome.className = "readout-title " + (trial.success ? "pass" : "fail");
      setText("trial-stats", "Final error L/R " + trial.error_mm.map(value => value.toFixed(1) + " mm").join(" / ") +
        " · minimum tool clearance " + trial.clearance_mm.toFixed(1) + " mm");
      setText("condition-description", "Mounts " + Math.round(scene.half_spacing * 2000) + " mm apart · " +
        Math.round(scene.delay_steps * bench.control_dt * 1000) + " ms observation lag · " + Math.round(scene.mass * 1000) + " g disk");
      play.disabled = false;
      time.disabled = false;
      byId("page-error").hidden = true;
    } catch (error) {
      if (selected === selection) displayError(error);
    }
  }

  for (const input of [condition, policy, seed]) input.addEventListener("change", loadTrial);
  time.addEventListener("input", () => {
    stop();
    scrub(Number(time.value));
  });
  play.addEventListener("click", () => {
    if (animation) {
      stop();
      return;
    }
    if (frame === trial.trace.length - 1) scrub(0);
    play.textContent = "Pause";
    const initialFrame = frame;
    let started = null;
    const animate = stamp => {
      if (started === null) started = stamp;
      scrub(initialFrame + Math.floor((stamp - started) / (1000 * bench.replay_dt)));
      if (frame === trial.trace.length - 1) stop();
      else animation = requestAnimationFrame(animate);
    };
    animation = requestAnimationFrame(animate);
  });

  const spacing = byId("spacing");
  spacing.disabled = false;
  const reach = bindPlot(byId("workspace"), (ctx, w, h) => drawWorkspace(ctx, w, h, bench, Number(spacing.value) / 1000));
  spacing.addEventListener("input", () => {
    setText("spacing-value", spacing.value + " mm");
    reach();
  });
  await loadTrial();
}

async function dataRelease() {
  const manifest = await getData("release.json");
  const groups = Object.values(manifest.audit.by_embodiment);
  setText("release-frames", number.format(groups.reduce((sum, group) => sum + group.row_count, 0)));
  setText("release-episodes", number.format(groups.reduce((sum, group) => sum + group.episode_count, 0)));
  setText("release-embodiments", groups.length);
  setText("release-id", manifest.release_id);
  byId("aloha-source").href = manifest.sources["lerobot-aloha-static-tape"].url;

  const checks = [
    ["Embodiment and lineage", ["unknown-embodiment", "mixed-lineage"]],
    ["Joint vector completeness", ["joint-vector"]],
    ["Frame sequence", ["frame-sequence", "fragmented-episode"]],
    ["Timestamps and sample rate", ["timestamp-grid", "invalid-timestamp", "sample-rate"]],
    ["World-frame coordinates", ["world-frame", "invalid-frame-claim"]]
  ];
  const descriptions = {
    "unknown-embodiment": "unknown embodiment",
    "mixed-lineage": "inconsistent lineage",
    "joint-vector": "joint vector has the wrong shape",
    "frame-sequence": "frame index repeats or skips",
    "timestamp-grid": "time differs from the declared grid",
    "sample-rate": "sample rate differs from the registry",
    "world-frame": "world coordinates are missing or invalid"
  };
  const fault = byId("fault");
  function runAudit() {
    const issues = manifest.fault_results[fault.value];
    byId("audit-steps").replaceChildren(...checks.map(([name, codes]) => {
      const item = document.createElement("li");
      const label = document.createElement("span");
      const status = document.createElement("span");
      const failed = codes.some(code => issues.some(issue => issue.code === code));
      label.textContent = name;
      status.textContent = failed ? "FAIL" : "PASS";
      status.className = failed ? "state issue" : "state";
      item.append(label, status);
      return item;
    }));
    const first = issues[0];
    setText("audit-summary", first
      ? "RELEASE BLOCKED · " + descriptions[first.code] + " at " + first.first + "."
      : "PASSED · all five checks for the 12-frame sample.");
  }
  fault.disabled = false;
  byId("run-audit").disabled = false;
  byId("run-audit").addEventListener("click", runAudit);
  fault.addEventListener("change", () => setText("audit-summary", "Run audit to inspect the selected candidate."));
  runAudit();

  const frame = byId("frame");
  function showFrame() {
    const {raw, canonical} = manifest.sample_records[Number(frame.value)];
    const pretty = value => "{\n" + Object.entries(value).map(([key, field]) =>
      "  " + JSON.stringify(key) + ": " + JSON.stringify(field, (_key, item) =>
        typeof item === "number" ? Number(item.toFixed(5)) : item)).join(",\n") + "\n}";
    setText("frame-text", frame.value);
    setText("raw-frame", pretty({
      time_ms: raw.time_ms, position_deg: raw.position_deg, fixture_xy_mm: raw.fixture_xy_mm
    }));
    setText("canonical-frame", pretty({
      time_s: canonical.time_s, sample_hz: canonical.sample_hz, position_rad: canonical.position_rad,
      world_xy_m: canonical.world_xy_m
    }));
  }
  frame.max = String(manifest.sample_records.length - 1);
  frame.disabled = false;
  frame.addEventListener("input", showFrame);
  showFrame();
}

function jointLabel(name) {
  return name.replaceAll("_", " ").replace(/^\w/, char => char.toUpperCase());
}

async function systemId() {
  const [fit, traces] = await Promise.all([getData("identification.json"), getData("response-traces.json")]);
  setText("baseline-rmse", fit.baseline_rmse_deg.toFixed(2) + "°");
  setText("identified-rmse", fit.model_rmse_deg.toFixed(2) + "°");
  setText("test-episodes", fit.test_episodes.length);
  byId("aloha-source").href = fit.dataset;
  const ci = fit.paired_improvement_ci_deg.map(value => value.toFixed(2) + "°").join(" to ");
  byId("holdout-note").textContent += " The paired episode-bootstrap 95% interval for the RMSE improvement is " + ci + ".";
  appendRows("joint-rows", fit.joints.map(joint => [
    jointLabel(joint.joint), joint.baseline_rmse_deg.toFixed(2) + "°", joint.model_rmse_deg.toFixed(2) + "°",
    joint.delay_samples * 20 + " ms", joint.effective_tau_ms.toFixed(0) + " ms"
  ]));

  const [episode, axis, time, canvas] = ["episode", "axis", "trace-time", "response-chart"].map(byId);
  choices(episode, fit.test_episodes.map(value => [String(value), "Episode " + value]));
  choices(axis, fit.joints.map((joint, i) => [String(i), jointLabel(joint.joint)]), "1");
  const toggles = ["measured", "command", "model"].map(byId);
  let trace = traces[episode.value][Number(axis.value)];
  const active = () => toggles.map(toggle => toggle.checked);
  const draw = bindPlot(canvas, (ctx, w, h) => drawTrace(ctx, w, h, trace.points, active(), Number(time.value)));

  function inspectPoint() {
    const point = trace.points[Number(time.value)];
    setText("trace-time-value", seconds(point[0]));
    setText("chart-position", seconds(point[0]) + " · " + point[1].toFixed(1) + "° measured");
    setText("point-values", "Measured " + point[1].toFixed(1) + "° · Command " + point[2].toFixed(1) +
      "° · Model " + point[3].toFixed(1) + "°");
    draw();
  }
  function selectTrace() {
    const joint = fit.joints[Number(axis.value)];
    trace = traces[episode.value][Number(axis.value)];
    time.max = String(trace.points.length - 1);
    time.value = String(Math.round((trace.points.length - 1) * .42));
    setText("joint-result", trace.baseline_rmse_deg.toFixed(2) + "° → " + trace.model_rmse_deg.toFixed(2) + "° RMSE");
    setText("joint-parameters", "Identified delay " + joint.delay_samples * 20 + " ms · time constant " +
      joint.effective_tau_ms.toFixed(0) + " ms");
    inspectPoint();
  }
  for (const input of [episode, axis]) input.addEventListener("change", selectTrace);
  for (const toggle of toggles) {
    toggle.disabled = false;
    toggle.addEventListener("change", draw);
  }
  time.disabled = false;
  time.addEventListener("input", inspectPoint);
  canvas.addEventListener("click", event => {
    const fraction = (event.offsetX - 49) / (canvas.clientWidth - 67);
    time.value = String(Math.round(Math.min(1, Math.max(0, fraction)) * Number(time.max)));
    inspectPoint();
  });
  selectTrace();
}

const pages = {home, benchmark, "data-release": dataRelease, "system-id": systemId};
pages[document.body.dataset.page]().catch(displayError);
