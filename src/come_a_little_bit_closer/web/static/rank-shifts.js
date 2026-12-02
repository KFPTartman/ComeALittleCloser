export function createRankShifts(panel, geographic, embedding, { colorFor, onFocus, onListen }) {
  const canvas = panel.querySelector("[data-rank-shift-canvas]");
  const status = panel.querySelector("[data-rank-shift-status]");
  const instruction = status.textContent;
  const context = canvas.getContext("2d");
  const geographicRanks = new Map(geographic.map((station, index) => [station.station_id, index + 1]));
  const embeddingRanks = new Map(embedding.map((station, index) => [station.station_id, index + 1]));
  const stations = new Map(geographic.concat(embedding).map((station) => [station.station_id, station]));
  const count = Math.max(geographic.length, embedding.length);
  const spacing = Math.max(7, Math.min(17, 180 / count));
  const rankY = (rank) => 12 + (rank - 1) * spacing;
  const outsideY = rankY(count) + 18;
  const shifts = Array.from(stations, ([stationId, station]) => {
    const from = geographicRanks.get(stationId), to = embeddingRanks.get(stationId);
    return { stationId, station, from, to, start: from ? rankY(from) : outsideY, end: to ? rankY(to) : outsideY };
  });
  const hasOutside = shifts.some(({ from, to }) => !from || !to);
  const height = hasOutside ? outsideY + 17 : rankY(count) + 12;
  const left = 22;
  let width = 0, right = 0, activeId = null;
  canvas.style.height = `${height}px`;

  function route(shift, highlighted) {
    const { start, end, from, to, stationId } = shift;
    const color = colorFor(stationId);
    const offset = (right - left) / 3;
    context.strokeStyle = context.fillStyle = color;
    context.globalAlpha = highlighted ? 1 : .46;
    context.lineWidth = highlighted ? 2.2 : 1;
    context.beginPath();
    context.moveTo(left, start);
    context.bezierCurveTo(left + offset, start, right - offset, end, right, end);
    context.stroke();
    const radius = highlighted ? 3.4 : 2.2;
    if (from) {
      context.beginPath(); context.arc(left, start, radius, 0, 2 * Math.PI); context.fill();
    }
    if (to) {
      context.beginPath(); context.arc(right, end, radius, 0, 2 * Math.PI); context.fill();
    }
  }

  function render() {
    if (!panel.open || !canvas.clientWidth) return;
    width = canvas.clientWidth;
    right = width - left;
    const resolution = Math.min(window.devicePixelRatio || 1, 2);
    const pixelWidth = Math.round(width * resolution), pixelHeight = Math.round(height * resolution);
    if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
      canvas.width = pixelWidth;
      canvas.height = pixelHeight;
    }
    context.setTransform(resolution, 0, 0, resolution, 0, 0);
    context.clearRect(0, 0, width, height);
    context.globalAlpha = 1;
    context.font = "9px Inter, sans-serif";
    context.textBaseline = "middle";
    context.fillStyle = "#9ab8b1";
    for (let rank = 1; rank <= count; rank++) {
      if (spacing < 12 && rank !== 1 && rank !== count && rank % 5 !== 0) continue;
      context.textAlign = "right"; context.fillText(String(rank), left - 7, rankY(rank));
      context.textAlign = "left"; context.fillText(String(rank), right + 7, rankY(rank));
    }
    if (hasOutside) {
      context.beginPath(); context.moveTo(left, outsideY); context.lineTo(right, outsideY);
      context.strokeStyle = "#76989166"; context.lineWidth = 1;
      context.setLineDash([3, 3]); context.stroke(); context.setLineDash([]);
      context.textAlign = "center";
      context.fillText("Outside ranked list", width / 2, outsideY + 10);
    }
    for (const shift of shifts) {
      if (shift.stationId !== activeId) route(shift, false);
    }
    const active = shifts.find((shift) => shift.stationId === activeId);
    if (active) route(active, true);
    context.globalAlpha = 1;
  }

  function draw(stationId) {
    activeId = stationId;
    const shift = shifts.find((entry) => entry.stationId === stationId);
    status.textContent = shift
      ? `${shift.station.name} · geographic ${shift.from ? `#${shift.from}` : "outside list"} → embedding ${shift.to ? `#${shift.to}` : "outside list"}`
      : instruction;
    render();
  }

  function nearest(event) {
    const bounds = canvas.getBoundingClientRect();
    const x = event.clientX - bounds.left, y = event.clientY - bounds.top;
    const fraction = Math.max(0, Math.min(1, (x - left) / (right - left)));
    const curve = fraction * fraction * (3 - 2 * fraction);
    let closest = null, distance = 8;
    for (const shift of shifts) {
      const vertical = Math.abs(y - (shift.start + curve * (shift.end - shift.start)));
      if (vertical < distance) {
        closest = shift;
        distance = vertical;
      }
    }
    return closest;
  }

  canvas.addEventListener("pointermove", (event) => {
    const shift = nearest(event);
    canvas.style.cursor = shift ? "pointer" : "";
    onFocus(shift?.stationId ?? null);
  });
  canvas.addEventListener("pointerleave", () => onFocus(null));
  canvas.addEventListener("click", (event) => {
    const shift = nearest(event);
    if (shift) onListen(shift.station);
  });
  canvas.addEventListener("keydown", (event) => {
    const index = shifts.findIndex((shift) => shift.stationId === activeId);
    if (event.key === "Enter" && index >= 0) {
      event.preventDefault();
      onListen(shifts[index].station);
    }
    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      const step = event.key === "ArrowDown" ? 1 : -1;
      const next = index < 0 && step < 0 ? shifts.length - 1 : (index + step + shifts.length) % shifts.length;
      onFocus(shifts[next].stationId);
    }
  });
  const observer = new ResizeObserver(render);
  observer.observe(canvas);
  panel.addEventListener("toggle", render);

  return {
    draw,
    dispose() {
      observer.disconnect();
      panel.removeEventListener("toggle", render);
    },
  };
}
