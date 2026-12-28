// Article camera: f = 500 px, R = diag(1,-1,-1), optical depth in mm.
(() => {
  "use strict";
  function world(u, v, depth, half) {
    const shift = half ? 0.5 : 0;
    return [400 + (u + shift - 256) * depth / 500,
            100 - (v + shift - 256) * depth / 500, 800 - depth];
  }
  function measure(u, v, depth, half) {
    const surface = world(u, v, depth, half);
    return {surface, approachZ: surface[2] + 50, span: 10 * depth / 500,
      halfStep: 0.5 * depth / 500};
  }
  if (typeof module !== "undefined" && module.exports) {
    module.exports = {world, measure};
    return;
  }
  for (const root of document.querySelectorAll(".lento-camera")) {
    const find = selector => root.querySelector(selector);
    const controls = find("[data-controls]");
    if (!controls || !controls.hidden) continue;
    const sliders = [...controls.querySelectorAll("input[type=range]")];
    const half = find("[data-half]");
    const point = find("[data-point]");
    if (sliders.length !== 3 || !half || !point) continue;
    function update() {
      const [u, v, depth] = sliders.map(slider => {
        find('[data-current="' + slider.dataset.name + '"]').textContent = slider.value;
        return slider.valueAsNumber;
      });
      const {surface, approachZ, span, halfStep} = measure(u, v, depth, half.checked);
      const [x, y, z] = surface.map(value => value.toFixed(1));
      find("[data-result]").textContent = "x = " + x + "，y = " + y + "，z = " + z;
      find("[data-approach]").textContent = approachZ;
      find("[data-span]").textContent = span.toFixed(2);
      const delta = halfStep.toFixed(3);
      const dx = half.checked ? 0.5 : 0;
      find("[data-shift]").textContent = half.checked
        ? "与整数索引相比，x 增加 " + delta + " 毫米，y 减少 " + delta + " 毫米，z 不变。"
        : "行列各加半像素时，x 会增加 " + delta + " 毫米，y 会减少 " + delta + " 毫米，z 不变。";
      point.setAttribute("cx", u + dx);
      point.setAttribute("cy", v + dx);
      find("[data-line]").setAttribute("d", "M256 256H" + (u + dx) + "V" + (v + dx));
    }
    controls.addEventListener("input", update);
    find("button").addEventListener("click", () => {
      for (const slider of sliders) slider.value = slider.defaultValue;
      half.checked = false;
      update();
    });
    update();
    controls.hidden = false;
    find("[data-static]").hidden = true;
  }
})();
