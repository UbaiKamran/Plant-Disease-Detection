const INFO = {
  Potato___Early_blight: ["Early blight", "Potato", "Brown spots with target-like rings, usually on older, lower leaves first. A fungus causes it.", "Remove badly spotted leaves, water at the base and keep foliage dry. A protectant fungicide registered for potato slows the spread. Rotate crops next season."],
  Potato___Late_blight: ["Late blight", "Potato", "Dark, water-soaked patches that grow quickly, often with white fuzz underneath in damp weather.", "Act today. Remove and destroy infected plants, don’t compost them, and ask an agriculture officer which late blight fungicide to use on the rest."],
  Potato___healthy: ["Healthy", "Potato", "Even green colour with no spots, rings or mould.", "Nothing to treat. Keep checking lower leaves each week, especially after rain."],
  Tomato_Bacterial_spot: ["Bacterial spot", "Tomato", "Many small, dark, greasy-looking spots, sometimes with yellow edges.", "Avoid overhead watering and don’t handle wet plants. Copper sprays can slow it but won’t cure it. Start next season with clean seed."],
  Tomato_Early_blight: ["Early blight", "Tomato", "Brown spots with target-like rings and yellowing around them, starting low on the plant.", "Remove the lowest affected leaves, mulch the soil and improve airflow. A protectant fungicide registered for tomato slows the spread."],
  Tomato_Late_blight: ["Late blight", "Tomato", "Large grey-green or brown patches that spread fast, with white fuzz underneath in damp weather.", "Act today. Remove and destroy infected plants, and ask an agriculture officer which late blight fungicide to use on the rest."],
  Tomato_Leaf_Mold: ["Leaf mould", "Tomato", "Pale yellow patches on top, with olive or grey mould on the underside.", "Lower the humidity: space plants out, ventilate tunnels and water in the morning. Choose resistant varieties next time."],
  Tomato_Septoria_leaf_spot: ["Septoria leaf spot", "Tomato", "Many small round spots with pale centres and dark edges.", "Remove affected lower leaves, mulch the soil and keep foliage dry. Use a registered fungicide if it keeps climbing."],
  Tomato_Spider_mites_Two_spotted_spider_mite: ["Spider mites", "Tomato", "Fine yellow speckling, and thin webbing under the leaf. These are tiny pests, not an infection.", "Wash the undersides with water, then use insecticidal soap or neem oil. Avoid broad insecticides, which kill the insects that eat mites."],
  Tomato__Target_Spot: ["Target spot", "Tomato", "Small brown spots that widen into pale rings. Easy to confuse with spider mite damage early on.", "Remove affected leaves, thin the plant for airflow and use a registered fungicide if it spreads."],
  Tomato__Tomato_YellowLeaf__Curl_Virus: ["Yellow leaf curl virus", "Tomato", "Leaves curl upward, turn yellow at the edges and stay small. Whiteflies carry it.", "There is no cure. Remove infected plants, control whiteflies and protect young plants with fine netting."],
  Tomato__Tomato_mosaic_virus: ["Mosaic virus", "Tomato", "Mottled light and dark green, sometimes with narrow or twisted leaves.", "There is no cure. Remove infected plants, then wash your hands with soap and disinfect tools before touching others."],
  Tomato_healthy: ["Healthy", "Tomato", "Even green colour with no spots, curling or mould.", "Nothing to treat. Keep checking the undersides of leaves each week."],
};
const $ = id => document.getElementById(id);
const full = c => `${INFO[c][1]} ${INFO[c][0].toLowerCase()}`;
const inline = c => full(c)[0].toLowerCase() + full(c).slice(1);   // for mid-sentence use
const pct = (v, d = 1) => (v * 100).toFixed(d) + "%";
function el(tag, props = {}, ...kids) {
  const n = Object.assign(document.createElement(tag), props);
  n.append(...kids.filter(k => k != null));
  return n;
}

/* ---------- diagnosis ---------- */
// The host rejects uploads over 4.5 MB, so large photos are shrunk first. The model only sees 256 x 256 pixels.
async function fitUpload(blob) {
  if (blob.size <= 4e6) return blob;
  try {
    const bmp = await createImageBitmap(blob);
    const k = Math.min(1, 2048 / Math.max(bmp.width, bmp.height));
    const c = el("canvas", { width: Math.round(bmp.width * k), height: Math.round(bmp.height * k) });
    c.getContext("2d").drawImage(bmp, 0, 0, c.width, c.height);
    bmp.close();
    return await new Promise(done => c.toBlob(b => done(b || blob), "image/jpeg", 0.92));
  } catch { return blob; }      // not a photo the browser can read: let the server explain
}

let run = 0, shownUrl = null;
async function diagnose(blob, src, truth = null) {
  const id = ++run, leaf = $("leaf"), answer = $("answer");
  if (shownUrl) URL.revokeObjectURL(shownUrl);
  shownUrl = src ? null : URL.createObjectURL(blob);
  leaf.src = src || shownUrl;
  leaf.alt = truth ? `Leaf photo labelled ${full(truth)}` : "Your leaf photo";
  leaf.hidden = false;
  leaf.classList.remove("arrive"); void leaf.offsetWidth; leaf.classList.add("arrive");
  document.querySelectorAll("#strip button").forEach(b => b.setAttribute("aria-pressed", String(b.dataset.src === src)));
  $("sheet").classList.add("busy");
  try {
    const body = new FormData();
    body.append("photo", await fitUpload(blob), "leaf");
    const r = await fetch("/api/diagnose", { method: "POST", body });
    const data = await r.json().catch(() => ({}));
    if (id !== run) return;
    if (!r.ok) throw new Error(typeof data.detail === "string" ? data.detail : "The photo could not be checked. Try another one.");
    show(data, truth);
  } catch (e) {
    if (id !== run) return;
    if (!truth && e.message.includes("could not be read")) leaf.hidden = true;
    answer.replaceChildren(el("p", { className: "notice", textContent:
      e instanceof TypeError ? "The app isn’t responding. Check that server.py is still running, then try again." : e.message }));
  } finally {
    if (id === run) $("sheet").classList.remove("busy");
  }
}

function show(d, truth) {
  // name the likeliest class that agrees with the yes/no answer
  const best = d.top.find(t => t.label.endsWith("healthy") !== d.diseased) || d.top[0];
  const [name, crop, look, act] = INFO[best.label];
  const verdict = d.diseased ? "Diseased" : "Healthy", kids = [];
  kids.push(el("div", { className: "name", textContent: d.unfamiliar ? "Not sure" : verdict }));
  const certainty = d.sure >= 0.995 ? "more than 99%" : pct(d.sure, 0);
  kids.push(el("p", { className: "sure", textContent: d.unfamiliar
    ? `The closest match is ${inline(best.label)}, but don’t act on it.`
    : `The model is ${certainty} sure this ${crop.toLowerCase()} leaf is ${verdict.toLowerCase()}${d.sure < 0.7 ? ", which is low" : ""}.${d.diseased ? ` Most likely disease: ${name.toLowerCase()}.` : ""}` }));
  if (d.unfamiliar) kids.push(el("p", { className: "notice", textContent:
    "This photo looks different from the leaves the model learned from. It works on PlantVillage photos of tomato and potato leaves, such as the ones in the test_photos folder." }));
  // a high percentage would contradict "Not sure", so the bars only show for familiar photos
  if (!d.unfamiliar) kids.push(el("ul", { className: "odds" }, ...d.top.map(t => {
    const b = el("b"); b.style.width = pct(t.p);
    return el("li", {}, el("span", { textContent: full(t.label) }), el("span", { textContent: t.p < 0.001 ? "under 0.1%" : pct(t.p) }), el("i", {}, b));
  })));
  if (!d.unfamiliar) {
    kids.push(el("dl", { className: "advice" },
      el("div", {}, el("dt", { textContent: "What to look for" }), el("dd", { textContent: look })),
      el("div", {}, el("dt", { textContent: "What to do" }), el("dd", { textContent: act }))));
  }
  const strip = el("div", { role: "img", ariaLabel: "Share of each colour measured in the photo" });
  d.hues.forEach((v, i) => { const s = el("span"); s.style.cssText = `flex:${v} 0 0;background:hsl(${i * 20 + 10} 42% 45%)`; strip.append(s); });
  kids.push(el("div", { className: "hue" }, el("span", { textContent: "Colours it measured" }), strip));
  if (truth) kids.push(el("p", { className: "truth", textContent: truth === best.label
    ? `The dataset agrees: this leaf is labelled ${inline(truth)}.`
    : `The model got this one wrong. The dataset labels this leaf ${inline(truth)}.` }));
  $("answer").replaceChildren(...kids);
}

/* ---------- photo input ---------- */
$("file").addEventListener("change", e => { const f = e.target.files[0]; if (f) diagnose(f); e.target.value = ""; });
addEventListener("paste", e => { const f = [...(e.clipboardData?.files || [])][0]; if (f) diagnose(f); });
addEventListener("dragover", e => { e.preventDefault(); document.body.classList.add("dragging"); });
addEventListener("dragleave", e => { if (!e.relatedTarget) document.body.classList.remove("dragging"); });
addEventListener("drop", e => { e.preventDefault(); document.body.classList.remove("dragging"); const f = e.dataTransfer.files[0]; if (f) diagnose(f); });

/* ---------- contact sheet ---------- */
const samples = await (await fetch("/static/samples/manifest.json")).json();
let round = 0;
const pick = async (c, src) => diagnose(await (await fetch(src)).blob(), src, c);
function drawStrip() {
  $("strip").replaceChildren(...Object.keys(INFO).map(c => {
    const src = `/static/samples/${samples[c][round % samples[c].length].file}`;
    const b = el("button", { type: "button", onclick: () => { pick(c, src); if (innerWidth < 820) scrollTo({ top: 0 }); } },
      el("img", { src, alt: "", loading: "lazy" }), el("span", {}, INFO[c][0], el("small", { textContent: INFO[c][1] })));
    b.dataset.src = src; b.setAttribute("aria-pressed", "false");
    return b;
  }));
}
$("shuffle").onclick = () => { round++; drawStrip(); };
drawStrip();
const first = "Potato___Early_blight";
pick(first, `/static/samples/${samples[first][0].file}`);

/* ---------- accuracy ---------- */
const R = await (await fetch("/static/results.json")).json();
const MODEL = { svm: "SVM", rf: "Random Forest", knn: "KNN" };
const KIND = { combined: ["Colour and texture", "--s1"], color: ["Colour only", "--s2"], texture: ["Texture only", "--s3"] };
const get = (m, e) => R.rows.find(r => r.model === m && r.experiment === e);
$("acc-h").textContent = `Right on ${R.yes_no.correct.toLocaleString("en")} of ${R.deployed.n_test.toLocaleString("en")} test leaves`;
$("acc-p").textContent = `That is ${pct(R.yes_no.accuracy)} for diseased or healthy, with ${R.yes_no.diseased_missed} of ${R.yes_no.diseased.toLocaleString("en")} diseased leaves missed. Naming the exact condition is harder: it was right on ${pct(R.deployed.accuracy)}, with a macro F1 of ${R.deployed.f1.toFixed(3)}. The charts below are about that harder task.`;
$("how-model").textContent = R.how;
$("field-p").textContent = `These scores are for photos taken like the training set: one leaf on the same grey paper, in similar light. White paper or different lighting can already confuse it. On ${R.field.n} photos from real fields, only ${R.field.correct} answers were right, and the app said “Not sure” on ${R.field.not_sure} of them. Treat any answer as a first guess and check with an agriculture officer before you spray.`;

const tip = el("div", { id: "tip", hidden: true }); document.body.append(tip);
function hover(node, text) {
  node.addEventListener("pointermove", e => { tip.hidden = false; tip.textContent = text;
    tip.style.left = Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 8) + "px"; tip.style.top = e.clientY + 16 + "px"; });
  node.addEventListener("pointerleave", () => { tip.hidden = true; });
}

(function dots() {
  $("legend").replaceChildren(...Object.values(KIND).map(([t, c]) => { const i = el("i"); i.style.background = `var(${c})`; return el("span", {}, i, t); }));
  const NS = "http://www.w3.org/2000/svg", W = 520, H = 270, L = 6, Rr = 26, top = 6;
  const all = Object.keys(MODEL).flatMap(m => Object.keys(KIND).map(k => get(m, k).f1));
  const lo = Math.floor(Math.min(...all) * 10) / 10, x = v => L + (v - lo) / (1 - lo) * (W - L - Rr);
  const mk = (t, a, txt) => { const n = document.createElementNS(NS, t); for (const k in a) n.setAttribute(k, a[k]); if (txt != null) n.textContent = txt; return n; };
  const svg = mk("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Macro F1 by model and feature set. The same values are in the table below." });
  for (let v = lo; v < 1.001; v += 0.1) {
    svg.append(mk("line", { x1: x(v), x2: x(v), y1: top, y2: H - 26, stroke: "var(--line)" }));
    svg.append(mk("text", { x: x(v), y: H - 6, "text-anchor": "middle" }, v.toFixed(1)));
  }
  Object.keys(MODEL).forEach((m, i) => {
    const y = top + 54 + i * 78, vals = Object.keys(KIND).map(k => get(m, k).f1);
    svg.append(mk("text", { x: L, y: y - 26, class: "k" }, MODEL[m]));
    svg.append(mk("line", { x1: x(Math.min(...vals)), x2: x(Math.max(...vals)), y1: y, y2: y, stroke: "var(--paper-deep)", "stroke-width": 2 }));
    ["texture", "color", "combined"].forEach(k => {
      const r = get(m, k), g = mk("g", {});
      g.append(mk("circle", { cx: x(r.f1), cy: y, r: 16, fill: "transparent" }),
        mk("circle", { cx: x(r.f1), cy: y, r: 8, fill: `var(${KIND[k][1]})`, stroke: "var(--page)", "stroke-width": 2 }));
      hover(g, `${MODEL[m]}, ${KIND[k][0].toLowerCase()}: F1 ${r.f1.toFixed(3)}, accuracy ${pct(r.accuracy)}`);
      svg.append(g);
      if (k === "combined") svg.append(mk("text", { x: x(r.f1), y: y - 15, "text-anchor": "middle", class: "v" }, r.f1.toFixed(3)));
    });
  });
  $("dots").append(svg);
})();

(function matrix() {
  const { classes, counts } = R.confusion, box = $("matrix"), out = $("readout");
  const totals = counts.map(r => r.reduce((a, b) => a + b, 0));
  counts.forEach((row, i) => {
    box.append(el("div", { className: "r", textContent: full(classes[i]) }));
    row.forEach((n, j) => {
      const v = n / totals[i], c = el("div", { className: "cell", textContent: n || "" });
      // one hue, light to dark; square root keeps the rare mistakes visible
      const s = Math.sqrt(v);
      c.style.background = n ? `color-mix(in oklab, #1f5230 ${(12 + 88 * s).toFixed(0)}%, #e9e5ec)` : "#e9e5ec";
      c.style.color = s > .45 ? "#fff" : "var(--ink)";
      const msg = i === j ? `${n} of ${totals[i]} ${inline(classes[i])} leaves were identified correctly (${pct(v)}).`
        : `${n} of ${totals[i]} ${inline(classes[i])} leaves were called ${inline(classes[j])}.`;
      c.addEventListener("pointerenter", () => { out.textContent = msg; });
      box.append(c);
    });
  });
  box.append(el("div"), ...classes.map(c => el("div", { className: "c", textContent: full(c) })));
  let worst = [0, 0, 0];
  counts.forEach((r, i) => r.forEach((n, j) => { if (i !== j && n > worst[0]) worst = [n, i, j]; }));
  out.textContent = `Most common mistake: ${worst[0]} of ${totals[worst[1]]} ${inline(classes[worst[1]])} leaves were called ${inline(classes[worst[2]])}.`;
})();

(function table() {
  const E = { combined: "Colour and texture", color: "Colour only", texture: "Texture only", combined_smote: "Colour and texture, with SMOTE", tomato_only: "Tomato leaves only", combined_no_near_duplicates: "Colour and texture, near-copies removed" };
  const head = el("tr", {}, ...["Model", "Experiment", "Accuracy", "Precision", "Recall", "F1"].map(t => el("th", { textContent: t, scope: "col" })));
  const body = R.rows.map(r => el("tr", {}, ...[MODEL[r.model], E[r.experiment], pct(r.accuracy, 2), pct(r.precision, 2), pct(r.recall, 2), r.f1.toFixed(4)].map(t => el("td", { textContent: t }))));
  $("table").append(el("table", {}, el("thead", {}, head), el("tbody", {}, ...body)));
})();
