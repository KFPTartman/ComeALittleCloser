(() => {
  function add(parent, tag, className, content = "") {
    const element = document.createElement(tag);
    if (className) element.className = className;
    element.textContent = content;
    parent.append(element);
    return element;
  }

  function renderPlot(target, { rows, domain, ticks, tickLabel, ceiling }) {
    const position = (value) => `${100 * (value - domain[0]) / (domain[1] - domain[0])}%`;
    const fragment = document.createDocumentFragment();
    const axis = add(fragment, "div", "findings-axis");
    axis.setAttribute("aria-hidden", "true");
    const tickTrack = add(axis, "div", "findings-ticks");
    for (const tick of ticks) {
      const label = add(tickTrack, "span", "findings-tick", tickLabel(tick));
      label.style.left = position(tick);
    }
    const list = add(fragment, "ul", "findings-rows");
    for (const row of rows) {
      const entry = add(list, "li", "findings-row");
      const name = add(entry, "div", "findings-model");
      add(name, "strong", "", row.model);
      if (row.detail) add(name, "small", "", row.detail);

      const track = add(entry, "div", "findings-track");
      track.setAttribute("aria-hidden", "true");
      for (const tick of ticks) {
        const gridline = add(track, "span", tick === 0 ? "chart-gridline chart-zero" : "chart-gridline");
        gridline.style.left = position(tick);
      }
      if (ceiling !== undefined) {
        const marker = add(track, "span", "chart-ceiling");
        marker.style.left = position(ceiling);
      }

      const values = add(entry, "div", "findings-values");
      row.marks.forEach((mark, index) => {
        const y = row.marks.length === 1 ? 50 : 29 + 42 * index / (row.marks.length - 1);
        if (mark.low !== undefined) {
          const bar = add(track, "span", `chart-interval ${mark.tone}`);
          bar.style.left = position(mark.low);
          bar.style.right = `calc(100% - ${position(mark.high)})`;
          bar.style.top = `${y}%`;
        }
        if (mark.point !== undefined) {
          const point = add(track, "span", `chart-point ${mark.tone}`);
          point.style.left = position(mark.point);
          point.style.top = `${y}%`;
        }
        const value = add(values, "span", `findings-value ${mark.tone}`, mark.value);
        value.title = mark.label;
        value.setAttribute("aria-label", `${mark.label}, ${mark.value}`);
      });
    }
    target.replaceChildren(fragment);
  }

  const signed = (value) => value < 0 ? `−${Math.abs(value)}` : String(value);
  const percent = (value) => `${(100 * value).toFixed(1)}%`;
  const percentTick = (value) => `${Math.round(100 * value)}%`;

  function showProbes(data, split, population, target, caption) {
    const smallest = population === "small";
    const key = smallest ? (split === "random" ? "smallRandom" : "smallSpatial") : split;
    const rows = data.filter((row) => row[key]).map((row) => {
      const measurements = row[key];
      const low = measurements[0], high = measurements.at(-1);
      return {
        model: row.model,
        detail: `Layer ${row.layer}`,
        marks: [{
          low,
          high,
          point: smallest ? measurements[1] : undefined,
          tone: row.family === "decoder" ? "tone-a" : "tone-e",
          label: smallest ? "Gain and pooled 95% interval in kilometers" : "Seed range in kilometers",
          value: smallest ? `${measurements[1]} [${low}, ${high}] km` : `${signed(low)} to ${signed(high)} km`,
        }],
      };
    });
    renderPlot(target, { rows, domain: [-20, 400], ticks: [0, 100, 200, 300, 400], tickLabel: (value) => String(value) });
    caption.textContent = smallest
      ? "Gain over the country centroid in km. Dots show the pooled gain for the smallest fifth; whiskers show the 95% block-bootstrap interval. This analysis was frozen for the eight decoder models."
      : "Gain over the country centroid in km. Ranges span the three test seeds at each model’s frozen layer, chosen on validation.";
  }

  function showReflection(data, pooling, target) {
    const rows = data.map((row) => ({
      model: row.model,
      marks: row[pooling].map(([low, high], index) => ({
        low,
        high,
        tone: index === 0 ? "tone-b" : "tone-a",
        label: index === 0 ? "Base seed range" : "Retrieval-tuned seed range",
        value: `${percent(low)}–${percent(high)}`,
      })),
    }));
    renderPlot(target, { rows, domain: [0, .30], ticks: [0, .05, .10, .15, .20, .25, .30], tickLabel: percentTick });
  }

  function showSearch(data, split, target, caption) {
    const labels = ["Plain cosine", "Standard use", "Geographic instruction", "Full remedy"];
    const colors = ["tone-b", "tone-c", "tone-d", "tone-a"];
    const rows = data.models.map((row) => ({
      model: row.model,
      detail: row.passedRuns === null
        ? "Descriptive · standard use unavailable"
        : `${row.passedRuns}/6 intervals above zero${row.descriptive ? " · descriptive" : ""}`,
      marks: row[split].map((point, index) => ({
        point: point === null ? undefined : point,
        label: labels[index],
        tone: colors[index],
        value: point === null ? "—" : percent(point),
      })),
    }));
    const ceiling = data.ceiling[split];
    renderPlot(target, { rows, domain: [0, .55], ticks: [0, .10, .20, .30, .40, .50], tickLabel: percentTick, ceiling });
    caption.textContent = `The true-distance ceiling is ${percent(ceiling)} for this split. Intervals compare the full remedy with standard use across both splits and three seeds. Only harrier-27B and e5-mistral passed all six.`;
  }

  function bind(controls, update) {
    controls.forEach((control) => control.addEventListener("change", update));
    update();
  }

  fetch("/static/findings-data.json").then((response) => {
    if (!response.ok) throw new Error("Findings data unavailable");
    return response.json();
  }).then((data) => {
    const probeSplit = document.querySelector("[data-probe-split]");
    const population = document.querySelector("[data-probe-population]");
    const probePlot = document.querySelector("[data-probe-plot]");
    const probeCaption = document.querySelector("[data-probe-caption]");
    bind([probeSplit, population], () => showProbes(data.probes, probeSplit.value, population.value, probePlot, probeCaption));
    const pooling = document.querySelector("[data-reflection-pooling]");
    const reflectionPlot = document.querySelector("[data-reflection-plot]");
    bind([pooling], () => showReflection(data.reflection, pooling.value, reflectionPlot));
    const searchSplit = document.querySelector("[data-search-split]");
    const searchPlot = document.querySelector("[data-search-plot]");
    const searchCaption = document.querySelector("[data-search-caption]");
    bind([searchSplit], () => showSearch(data.search, searchSplit.value, searchPlot, searchCaption));
  }).catch(() => { document.querySelector("[data-findings-error]").hidden = false; });
})();
