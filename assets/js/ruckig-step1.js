// Symmetric rest-to-rest motion only. Units: m, s. No Ruckig runtime in the browser.
(function () {
  "use strict";

  function profile(distance, limit) {
    if (!Number.isFinite(distance) || distance < 0 || distance > 10 ||
        !Number.isFinite(limit) || limit < 0.1 || limit > 3) {
      throw new RangeError("Outside the distance or speed slider range");
    }
    const A = 1, J = 2;
    const knee = A * A / J;
    const capTime = limit <= knee ? 2 * Math.sqrt(limit / J) : limit / A + A / J;
    const capDistance = limit * capTime;
    // At an exact switch, decimal slider values may differ from the product by a few ulps.
    const reachesLimit = distance >= capDistance - 8 * Number.EPSILON * capDistance;
    let speed;
    if (reachesLimit) speed = limit;
    else if (distance <= 2 * A ** 3 / J ** 2) speed = Math.cbrt(J * distance ** 2 / 4);
    else speed = (Math.sqrt(knee ** 2 + 4 * A * distance) - knee) / 2;

    const ramp = Math.min(A / J, Math.sqrt(speed / J));
    const hold = speed > knee ? (speed - knee) / A : 0;
    const cruise = distance > capDistance * (1 + 8 * Number.EPSILON)
      ? (distance - capDistance) / limit : 0;
    const times = [ramp, hold, ramp, cruise, ramp, hold, ramp];
    return {times, speed, acceleration: J * ramp, capDistance,
      duration: 4 * ramp + 2 * hold + cruise};
  }

  // A linear acceleration integrates to an exact quadratic Bézier segment in (time, speed).
  function paths({times, duration, acceleration, speed}) {
    if (!duration) return {velocity: "M0 86H600", acceleration: "M0 68H600"};
    const x = t => 600 * t / duration;
    const y = v => 86 - 80 * v / speed;
    const z = a => 68 - 62 * a / acceleration;
    const ends = [acceleration, acceleration, 0, 0, -acceleration, -acceleration, 0];
    let t = 0, v = 0, a = 0, vp = "M0 86", ap = "M0 68";
    times.forEach((dt, i) => {
      if (dt === 0) return;
      vp += "Q" + x(t + dt / 2) + " " + y(v + a * dt / 2);
      t += dt;
      v += (a + ends[i]) * dt / 2;
      a = ends[i];
      vp += " " + x(t) + " " + y(v);
      ap += "L" + x(t) + " " + z(a);
    });
    return {velocity: vp, acceleration: ap};
  }

  function mount(root) {
    const find = name => root.querySelector("[data-" + name + "]");
    const distance = root.querySelector('[name="distance"]');
    const speed = root.querySelector('[name="speed"]');
    const buttons = root.querySelectorAll("[data-d]");
    if (!distance || !speed || distance.type !== "range" || typeof Math.cbrt !== "function") return;
    const fmt = n => String(Number(n.toPrecision(6)));

    function draw() {
      const d = distance.valueAsNumber, limit = speed.valueAsNumber;
      const plan = profile(d, limit);
      const [r, b, , c] = plan.times;
      const curves = paths(plan);
      for (const [field, name, unit] of [[distance, "distance", " m"], [speed, "speed", " m/s"]]) {
        const label = field.value + unit;
        find(name).textContent = label;
        field.setAttribute("aria-valuetext", label);
      }
      for (const button of buttons) {
        button.setAttribute("aria-pressed", String(+button.dataset.d === d && +button.dataset.v === limit));
      }
      find("duration").textContent = "总时长 " + fmt(plan.duration) + " s";
      find("shape").textContent = d === 0 ? "原地静止" :
        b ? (c ? "恒加速度与匀速平台都有" : "只有恒加速度平台") :
            (c ? "只有匀速平台" : "无平台");
      find("times").textContent = "斜坡各 " + fmt(r) + " s，恒加速度各 " + fmt(b) +
        " s，匀速 " + fmt(c) + " s。";
      find("threshold").textContent = "在此限速下，至少走 " + fmt(plan.capDistance) +
        " m 才能触及限速。" + (limit <= 0.5 ? "速度先受限，无法维持最大加速度。" :
          "行程超过 0.5 m 后才有恒加速度平台。");
      find("peak-v").textContent = "峰值 " + fmt(plan.speed) + " m/s";
      find("peak-a").textContent = "最大幅值 " + fmt(plan.acceleration) + " m/s²";
      find("end").textContent = fmt(plan.duration) + " s";
      find("velocity").setAttribute("d", curves.velocity);
      find("acceleration").setAttribute("d", curves.acceleration);
      find("velocity").parentNode.setAttribute("aria-label", d === 0 ? "速度恒为零" :
        "速度从零上升到 " + fmt(plan.speed) + " m/s，" + (c ? "匀速后" : "随即") + "降为零。");
      find("acceleration").parentNode.setAttribute("aria-label", d === 0 ? "加速度恒为零" :
        "加速度先正后负，幅值峰值 " + fmt(plan.acceleration) + " m/s²，末端回到零。");
    }
    draw();
    for (const field of [distance, speed]) field.addEventListener("input", draw);
    for (const button of buttons) button.addEventListener("click", () => {
      distance.value = button.dataset.d;
      speed.value = button.dataset.v;
      draw();
    });
    find("static").hidden = true;
    find("interactive").hidden = false;
  }

  if (typeof module !== "undefined" && module.exports) module.exports = {profile, paths};
  if (typeof document !== "undefined") document.querySelectorAll("[data-ruckig-step1]").forEach(mount);
})();
