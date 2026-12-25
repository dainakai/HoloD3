(() => {
  const root = document.currentScript.dataset.root;
  const menu = document.querySelector(".menu-toggle");
  if (menu) menu.onclick = () => menu.setAttribute("aria-expanded", menu.getAttribute("aria-expanded") !== "true");

  const box = document.querySelector("#search-box");
  const input = box.querySelector("input");
  const hits = box.querySelector(".hits");
  let index;
  function search() {
    if (!index) return;
    const terms = input.value.trim().toLowerCase().split(/\s+/).filter(Boolean);
    hits.replaceChildren();
    const matches = index.map(entry => {
      const title = entry.title.toLowerCase();
      const body = (entry.page + " " + entry.text).toLowerCase();
      const rank = terms.map(t => title.includes(t) ? 5 : body.includes(t) ? 1 : 0);
      return [entry, rank.includes(0) ? 0 : rank.reduce((a,b) => a+b,1)];
    }).filter(([,score]) => score).sort((a,b) => b[1]-a[1]).slice(0,12);
    for (const [item] of matches) {
      const link = document.createElement("a");
      link.href = root + item.url;
      link.textContent = item.title;
      const note = document.createElement("small");
      note.textContent = item.page;
      link.prepend(note);
      link.onclick = () => box.close();
      hits.append(link);
    }
    if (!matches.length) hits.textContent = "No matching sections.";
  }
  async function open() {
    box.showModal();
    input.select();
    if (!index) {
      hits.textContent = "Loading sections…";
      try {
        const response = await fetch(root + "search.json");
        if (!response.ok) throw Error(response.status);
        index = await response.json();
      } catch {
        hits.textContent = "The search index is unavailable. Try reloading this page.";
      }
    }
    search();
  }
  document.querySelector(".search-open").onclick = open;
  input.oninput = search;
  input.onkeydown = e => {
    if (e.key === "Enter" || e.key === "ArrowDown") {
      e.preventDefault();
      const link = hits.querySelector("a");
      if (e.key === "Enter") link?.click();
      else link?.focus();
    }
  };
  box.onclick = e => { if (e.target === box) box.close(); };
  document.addEventListener("keydown", e => {
    if (e.key === "/" && !e.metaKey && !e.ctrlKey && !e.altKey && !box.open && !e.target.matches("input,select,textarea")) {
      e.preventDefault();
      open();
    }
  });

  for (const pre of document.querySelectorAll("article pre:has(code)")) {
    const copy = document.createElement("button");
    copy.textContent = "Copy";
    copy.onclick = async () => {
      try {
        await navigator.clipboard.writeText(pre.querySelector("code").textContent);
        copy.textContent = "Copied";
      } catch {
        getSelection().selectAllChildren(pre.querySelector("code"));
        copy.textContent = "Selected";
      }
      setTimeout(() => { copy.textContent = "Copy"; }, 1600);
    };
    pre.append(copy);
  }

  const sample = document.querySelector(".specimen");
  if (!sample) return;
  const values = JSON.parse(sample.dataset.targets);
  const number = sample.querySelector("#particle-id");
  let selected = values.findIndex(p => p.id === Number(number.textContent));
  function show(i) {
    selected = (i+values.length) % values.length;
    const p = values[selected];
    number.textContent = p.id;
    for (const marker of sample.querySelectorAll(".pointer")) {
      marker.setAttribute("transform", `translate(${p.estimate[0]} ${p.estimate[1]})`);
    }
    sample.querySelectorAll("tbody tr").forEach((row, k) => {
      for (const [j,key] of ["estimate", "truth"].entries()) {
        row.cells[j+1].textContent = (p[key][k]/(k===2?1000:1)).toFixed(k===2?3:2);
      }
    });
  }
  for (const button of sample.querySelectorAll("button")) {
    button.onclick = () => show(selected + Number(button.dataset.step));
  }
  for (const image of sample.querySelectorAll(".micrograph")) {
    image.onclick = event => {
      const pos = new DOMPoint(event.clientX,event.clientY).matrixTransform(image.getScreenCTM().inverse());
      const d = p => Math.hypot(p.estimate[0]-pos.x, p.estimate[1]-pos.y);
      show(values.reduce((best,item,i) => d(item)<d(values[best]) ? i : best, 0));
    };
  }
})();
