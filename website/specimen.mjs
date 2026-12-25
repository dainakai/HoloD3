// A matched crop from the first single-camera reference frame, not an illustration.
export function specimen(script) {
  const data = JSON.parse(script.trim().slice("const BENCH = ".length, -1));
  const ref = data.cases.reference;
  const gate = data.gates.indexOf(4);
  const x = 460, y = 490, size = 320;
  const targets = ref.rows["center-phase"].frames[0].flatMap(row => {
    const [u, v, z, d, , matches] = row;
    const id = Array.isArray(matches) ? matches[gate] : matches;
    if (id < 0 || Math.min(u-x, v-y, x+size-u, y+size-v) < 14) return [];
    return [{ id, estimate: [u,v,z,d], truth: ref.truth[0][id] }];
  }).sort((a,b) => a.estimate[1] - b.estimate[1]);
  const active = targets.reduce((nearest, item) => {
    const distance = p => Math.hypot(p.estimate[0]-x-size/2, p.estimate[1]-y-size/2);
    return distance(item) < distance(nearest) ? item : nearest;
  });
  function panel(letter, title, src) {
    return `<div class="image-panel"><h3><i>${letter}</i>${title}</h3>
      <svg class="micrograph" viewBox="${x} ${y} ${size} ${size}" role="img" aria-label="${title}, central 3.2 mm field detail">
        <image href="${src}" width="1024" height="1024"/>
        <path d="M${x+14} ${y+size-16}h50" stroke="black" stroke-width="7"/>
        <path d="M${x+14} ${y+size-16}h50" stroke="white" stroke-width="4"/>
        <g class="pointer" transform="translate(${active.estimate[0]} ${active.estimate[1]})">
          <circle r="15" fill="none" stroke="white" stroke-width="4"/>
          <circle r="15" fill="none" stroke="#ec3915" stroke-width="2.8"/>
        </g>
      </svg></div>`;
  }
  return `<figure class="specimen" data-targets='${JSON.stringify(targets)}'>
    ${panel("a", "Hologram", "benchmarks/particles/reference.png")}
    ${panel("b", "Minimum intensity projection", "reference-minip.png")}
    <div class="measurement"><h3><i>c</i>Particle <span id="particle-id">${active.id}</span>
      <span class="cycle"><button aria-label="Previous particle" data-step="-1">←</button><button aria-label="Next particle" data-step="1">→</button></span></h3>
      <table aria-live="polite"><thead><tr><th>Quantity</th><th>Estimate</th><th>Truth</th></tr></thead><tbody>
      ${["x [px]", "y [px]", "z [mm]", "d [µm]"].map((label,i) => `<tr><td>${label}</td>
        <td>${(active.estimate[i]/(i===2?1000:1)).toFixed(i===2?3:2)}</td>
        <td>${(active.truth[i]/(i===2?1000:1)).toFixed(i===2?3:2)}</td></tr>`).join("")}
      </tbody></table>
      <p>Select a particle in either image to compare its measurements.</p>
    </div>
    <figcaption><b>Fig. 1</b> &nbsp; Single-view simulation, frame 1. The rings mark the same Center + phase detection in each image. Scale bars represent 0.5 mm. <a href="benchmarks/particles/#scene">Inspect the full frame</a></figcaption>
  </figure>`;
}
