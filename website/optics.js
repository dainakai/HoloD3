(() => {
  const source = document.querySelector("#optics-results");
  const data = JSON.parse(source.textContent);
  const fallback = document.querySelector("#measured-accuracy ~ .table-viewport");
  const figure = document.createElement("figure");
  figure.className = "optical-study";
  figure.innerHTML = `
    <div class="optical-controls">
      <label>Measure <select id="optical-metric">
        <optgroup label="Depth (µm)">
          <option value="depth_um_mae">Depth MAE (µm)</option>
          <option value="depth_um_median_ae">Depth median |error| (µm)</option>
          <option value="depth_um_p95_ae">Depth 95th percentile |error| (µm)</option>
        </optgroup>
        <optgroup label="Diameter (µm)">
          <option value="diameter_um_mae">Diameter MAE (µm)</option>
          <option value="diameter_um_median_ae">Diameter median |error| (µm)</option>
          <option value="diameter_um_p95_ae">Diameter 95th percentile |error| (µm)</option>
        </optgroup>
        <optgroup label="Detection">
          <option value="xy_px_mae">Mean XY distance (px)</option>
          <option value="recall">Recall (%)</option>
          <option value="precision">Precision (%)</option>
          <option value="f1">F1 (%)</option>
        </optgroup>
        <option value="pipeline_sec_per_frame">Pipeline time (s/frame)</option>
      </select></label>
      <label>XY gate <select id="optical-gate">${[0.5,1,2,4,8].map(gate =>
         `<option value="${gate}" ${gate === 4 ? "selected" : ""}>${gate} px</option>`).join("")}</select></label>
    </div>
    <table><thead><tr><th scope="col">Case / view</th><th scope="col">Original</th>
      <th scope="col">Scaled</th></tr></thead><tbody></tbody></table>
    <figcaption aria-live="polite"></figcaption>`;
  const metric = figure.querySelector("#optical-metric");
  const gate = figure.querySelector("#optical-gate");
  const caption = figure.querySelector("figcaption");
  function plot() {
    const key = metric.value;
    const timed = key === "pipeline_sec_per_frame";
    const percent = ["recall","precision","f1"].includes(key);
    gate.disabled = timed;
    const subset = data.filter(row => row.gate_px === Number(gate.value));
    const max = percent ? 1 : Math.max(...subset.map(row => row[key]));
    const body = figure.querySelector("tbody");
    body.replaceChildren();
    for (let i = 0; i < subset.length; i += 2) {
      const pair = subset.slice(i, i + 2);
      const row = body.insertRow();
      const title = document.createElement("th");
      title.scope = "row";
      const label = pair[0].case;
      title.textContent = label[0].toUpperCase() + label.slice(1) + " · " + pair[0].mode;
      row.append(title);
      for (const entry of pair) {
        const cell = row.insertCell();
        const value = entry[key];
        cell.textContent = percent ? (value * 100).toFixed(2) : value.toFixed(key.includes("diameter") || timed ? 3 : 2);
        const bar = document.createElement("span");
        bar.style.width = (100 * value / max) + "%";
        cell.append(bar);
      }
    }
    const label = metric.selectedOptions[0].textContent;
    figure.querySelector("table").setAttribute("aria-label", label);
    caption.textContent = label + " · " + (timed ? "One five-frame batch per row. The gate only affects scoring."
      : (percent ? "Higher is better." : "Matched particles only. Lower is better.") + " XY gate " + gate.value + " px.")
      + " Bars share a zero baseline and one scale across both columns.";
  }
  metric.onchange = gate.onchange = plot;
  plot();
  fallback.replaceWith(figure);
})();
