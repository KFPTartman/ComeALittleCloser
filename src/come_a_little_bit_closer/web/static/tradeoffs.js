export function createTradeoffPlot(points, geographicNeighbors, embeddingNeighbors, colorFor) {
  const stations = points.filter((point) => Number.isFinite(point.similarity));
  const farthest = d3.max(geographicNeighbors, (station) => station.distance_km);
  const cutoff = d3.min(embeddingNeighbors, (station) => station.similarity);
  const distance = d3.scaleSymlog().constant(25)
    .domain([0, Math.max(10, d3.max(stations, (station) => station.distance_km))]);
  const [lowest, highest] = d3.extent(stations, (station) => station.similarity);
  const padding = Math.max(.015, (highest - lowest) * .06);
  const cosine = d3.scaleLinear()
    .domain([Math.max(-1, lowest - padding), Math.min(1, highest + padding)]).nice(5);
  const cosineFormat = d3.format(".3~f");
  const distanceTicks = [0, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000, 10000, 20000]
    .filter((value) => value <= distance.domain()[1]);

  return {
    draw(context, frame, activeStation, metadata) {
      const { left, top, right, bottom } = frame;
      distance.range([left, right]);
      cosine.range([bottom, top]);
      context.save();
      context.font = "10px Inter, sans-serif";
      context.textBaseline = "middle";
      context.textAlign = "right";
      context.strokeStyle = "#afdad733";
      context.fillStyle = "#a1b9ba";
      for (const tick of cosine.ticks(5)) {
        const y = cosine(tick);
        context.beginPath(); context.moveTo(left, y); context.lineTo(right, y); context.stroke();
        context.fillText(cosineFormat(tick), left - 9, y);
      }
      context.textAlign = "center";
      let previousTick = -Infinity;
      for (const tick of distanceTicks) {
        const x = distance(tick);
        if (x - previousTick < 47) continue;
        previousTick = x;
        context.beginPath(); context.moveTo(x, top); context.lineTo(x, bottom); context.stroke();
        context.fillText(tick.toLocaleString(), x, bottom + 14);
      }
      context.fillStyle = "#dce7e5";
      context.font = "12px Inter, sans-serif";
      context.fillText("Distance from origin (km)", (left + right) / 2, bottom + 37);
      context.textAlign = "left";
      context.fillText("Cosine similarity", left, top - 21);

      context.setLineDash([4, 4]);
      if (farthest !== undefined) {
        const x = distance(farthest);
        context.strokeStyle = "#77caff80";
        context.beginPath(); context.moveTo(x, top); context.lineTo(x, bottom); context.stroke();
      }
      if (cutoff !== undefined) {
        const y = cosine(cutoff);
        context.strokeStyle = "#ffae7880";
        context.beginPath(); context.moveTo(left, y); context.lineTo(right, y); context.stroke();
      }
      context.setLineDash([]);

      const hits = [], ranked = [];
      context.fillStyle = "#89a9ad91";
      context.beginPath();
      for (const station of stations) {
        const x = distance(station.distance_km), y = cosine(station.similarity);
        const selected = station.geographic_rank !== null || station.embedding_rank !== null;
        const active = station.station_id === activeStation;
        const hit = { station: metadata.get(station.station_id), x, y, selected };
        hits.push(hit);
        if (active || selected) ranked.push({ ...hit, active });
        else context.rect(x - 1, y - 1, 2, 2);
      }
      context.fill();
      for (const { station, x, y, active } of ranked) {
        context.beginPath(); context.arc(x, y, active ? 5 : 3.6, 0, 2 * Math.PI);
        context.fillStyle = colorFor(station.station_id);
        context.fill();
        context.strokeStyle = active ? "#ffffff" : "#10252a";
        context.lineWidth = active ? 2 : 1;
        context.stroke();
      }
      context.restore();
      return hits;
    },
  };
}
