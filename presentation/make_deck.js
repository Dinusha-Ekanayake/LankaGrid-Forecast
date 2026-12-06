// Builds LankaGrid_Forecast.pptx from deck_data.json (scripts/presentation_data.py).
// Usage: node make_deck.js <path to the pptx skill's scripts/apply_theme.js>
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const D = JSON.parse(fs.readFileSync(path.join(__dirname, "deck_data.json"), "utf8"));
const OUT = path.join(__dirname, process.env.DECK_OUT || "LankaGrid_Forecast.pptx");
const APPLY_THEME = process.argv[2];

const THEME = {
  name: "LankaGrid", headFontFace: "Cambria", bodyFontFace: "Calibri",
  colors: { dk1: "1F2933", lt1: "FFFFFF", dk2: "102A43", lt2: "F0F4F8", accent1: "F0A202", accent2: "16837A",
            accent3: "9AA5B1", accent4: "D64545", accent5: "486581", accent6: "829AB1",
            hlink: "16837A", folHlink: "486581" },
};
const HEX = { amber: "F0A202", teal: "16837A", grey: "9AA5B1", navy: "102A43", red: "D64545",
              muted: "616E7C", grid: "E4E7EB" };

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; // 10 x 5.625 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "LankaGrid Forecast";
pres.author = "Dinusha Ekanayake";
const C = pres.SchemeColor;

pres.defineSlideMaster({
  title: "DARK", background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 1.0, w: 8.8, h: 0.9, fontSize: 44,
                                bold: true, color: C.background1, valign: "bottom", align: "left", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT", background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.3, w: 9.0, h: 0.6, fontSize: 28,
                                bold: true, color: C.text2, valign: "middle", align: "left", margin: 0 }, text: "" } },
    { text: { text: "LankaGrid Forecast  |  CM3720", options: { x: 0.5, y: 5.2, w: 4, h: 0.25, fontSize: 10,
                                                                 color: C.accent3, margin: 0 } } },
  ],
  slideNumber: { x: 9.0, y: 5.2, w: 0.5, h: 0.25, fontSize: 10, color: C.accent3, align: "right" },
});

const fmt = (v, d = 2) => Number(v).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
const chartText = () => ({ catAxisLabelColor: HEX.muted, valAxisLabelColor: HEX.muted, catAxisLabelFontFace: "+mn-lt",
  valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", titleFontFace: "+mn-lt", catAxisLabelFontSize: 10,
  valAxisLabelFontSize: 10, dataLabelFontSize: 10, titleFontSize: 12, titleColor: HEX.navy,
  valGridLine: { color: HEX.grid, size: 0.5 }, catGridLine: { style: "none" }, showLegend: false });

function content(title) {
  const s = pres.addSlide({ masterName: "CONTENT" });
  s.addText(title, { placeholder: "title" });
  return s;
}

function numberedCircle(s, n, x, y, name) {
  s.addShape(pres.shapes.OVAL, { x, y, w: 0.42, h: 0.42, fill: { color: C.accent1 }, line: { color: C.accent1 },
                                  objectName: `${name} marker` });
  s.addText(String(n), { x, y, w: 0.42, h: 0.42, fontSize: 16, bold: true, color: C.text2, align: "center",
                         valign: "middle", margin: 0, isTextBox: true, objectName: `${name} number` });
}

function stat(s, value, label, x, y, w, onDark, name, size = 32) {
  s.addText(value, { x, y, w, h: 0.6, fontSize: size, bold: true, color: onDark ? C.accent1 : C.accent2,
                     fontFace: THEME.headFontFace, margin: 0, isTextBox: true, objectName: `${name} value` });
  s.addText(label, { x, y: y + 0.6, w, h: 0.5, fontSize: 12, color: onDark ? C.background2 : C.text1,
                     margin: 0, valign: "top", isTextBox: true, objectName: `${name} label` });
}

function card(s, x, y, w, h, name) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: C.background2 },
                                              line: { color: C.background2 }, objectName: name });
}

const ds = D.dataset, lb = D.leaderboard, fin = lb.final, test = D.test, ex = D.explain;
const rows = lb.rows;
const best = rows.find((r) => r.key === D.selected);
const ref = rows.find((r) => r.key === "weekday mean");
const errorShare = (best.mae / ds.mean_gwh) * 100;

// 1. Title
{
  const s = pres.addSlide({ masterName: "DARK" });
  s.addText("LankaGrid Forecast", { placeholder: "title" });
  s.addText("Day ahead forecasting of Sri Lanka's national electricity generation", { x: 0.6, y: 2.0, w: 8.8,
    h: 0.5, fontSize: 20, color: C.background2, margin: 0, isTextBox: true, objectName: "subtitle" });
  s.addText("CM3720  |  Dinusha Ekanayake  |  December 2026", { x: 0.6, y: 2.55, w: 8.8, h: 0.35, fontSize: 14,
    color: C.accent3, margin: 0, isTextBox: true, objectName: "byline" });
  stat(s, `${ds.years} years`, "of official daily generation reports", 0.6, 3.6, 2.7, true, "years");
  stat(s, `${rows.length} models`, "compared under one protocol", 3.6, 3.6, 2.7, true, "models");
  stat(s, `${fmt(best.mae)} GWh`, `mean validation error, ${fmt(errorShare, 1)}% of a day`, 6.6, 3.6, 2.9, true, "error");
  s.addNotes("About 20 seconds. LankaGrid Forecast predicts tomorrow's total electricity generation for Sri Lanka "
    + `from ${ds.years} years of official data. ${rows.length} models were compared under one protocol, and the final `
    + `model is off by about ${fmt(best.mae)} GWh on an average day.`);
}

// 2. Problem
{
  const s = content("Why a day ahead forecast matters");
  const items = [
    ["Relevance to Sri Lanka", "The grid balances rain fed hydro, coal and imported oil, scheduled a day ahead. After the 2022 fuel crisis and power cuts, better planning saves fuel and foreign exchange."],
    ["The target", "Total national generation for the next day, in GWh, from the daily reports of the Public Utilities Commission of Sri Lanka (PUCSL)."],
    ["A realistic cutoff", "Reports appear with a delay, so the forecast for day D uses data up to day D minus 2 only. No future information leaks in."],
  ];
  items.forEach(([head, body], i) => {
    const y = 1.2 + i * 1.25;
    numberedCircle(s, i + 1, 0.5, y, `point ${i + 1}`);
    s.addText(head, { x: 1.1, y: y - 0.05, w: 4.9, h: 0.35, fontSize: 16, bold: true, color: C.text2, margin: 0,
                      isTextBox: true, objectName: `point ${i + 1} head` });
    s.addText(body, { x: 1.1, y: y + 0.3, w: 4.9, h: 0.75, fontSize: 14, color: C.text1, margin: 0, valign: "top",
                      isTextBox: true, objectName: `point ${i + 1} body` });
  });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 6.4, y: 1.15, w: 3.1, h: 3.7, rectRadius: 0.1,
    fill: { color: C.text2 }, line: { color: C.text2 }, objectName: "stat panel" });
  stat(s, `${fmt(ds.mean_gwh, 1)} GWh`, "average national generation per day", 6.7, 1.45, 2.6, true, "average");
  stat(s, `±${fmt(best.mae, 1)} GWh`, "typical daily error of the final model on five validation years", 6.7, 3.05, 2.6, true, "typical error");
  s.addNotes("About 35 seconds. Generation has to be scheduled a day ahead. The forecast target is the national daily "
    + "total from PUCSL. Because reports are published late, every forecast only uses data up to two days before "
    + "the forecast day, which is how the model would really be used.");
}

// 3. Data
{
  const s = content(`The data: ${ds.years} years of daily PUCSL reports`);
  s.addChart(pres.charts.LINE, [{ name: "GWh", labels: ds.monthly.labels.map((l) => (l.endsWith("-01") ? l.slice(0, 4) : "")), values: ds.monthly.gwh }], {
    x: 0.4, y: 1.05, w: 6.0, h: 3.9, ...chartText(), chartColors: [HEX.teal], lineSize: 2, lineDataSymbol: "none",
    showTitle: true, title: "Monthly mean of daily generation (GWh)", catAxisLabelFrequency: 1, catAxisLabelRotate: 0, catAxisLabelFontSize: 9,
    valAxisMinVal: 25, valAxisLabelFormatCode: "0", objectName: "generation chart" });
  stat(s, ds.days.toLocaleString("en-US") + " days", `${ds.first} to ${ds.last}`, 6.8, 1.15, 2.7, false, "days");
  stat(s, ds.trusted_days.toLocaleString("en-US"), "trusted days used for training and scoring", 6.8, 2.35, 2.7, false, "trusted");
  stat(s, ds.excluded_days.toLocaleString("en-US"), "days excluded: supply disruptions, missing or implausible reports", 6.8, 3.55, 2.7, false, "excluded");
  s.addNotes("About 35 seconds. The data are the official PUCSL daily generation reports, cross checked against an "
    + "independent published record. Days with supply disruptions, missing or implausible reports are flagged and "
    + "never used for training or scoring. The dip in 2022 is the fuel crisis with power cuts.");
}

// 4. Power mix
{
  const m = D.mix;
  const s = content("Where the power comes from");
  const colours = [HEX.teal, HEX.navy, HEX.amber, "829AB1", "BCCCDC"];
  s.addChart(pres.charts.BAR, Object.entries(m.series).map(([name, values]) => ({ name, labels: m.years, values })), {
    x: 0.4, y: 1.0, w: 6.3, h: 4.0, barDir: "col", barGrouping: "stacked", ...chartText(), showLegend: true, legendPos: "b",
    legendFontSize: 10, legendFontFace: "+mn-lt", legendColor: HEX.muted, chartColors: colours, showTitle: true,
    title: "Mean daily generation by source (GWh)", valAxisLabelFormatCode: "0", barGapWidthPct: 40, objectName: "mix chart" });
  const cards = [[`${m.share.Hydro}%`, `hydro share in ${m.latest_year}, set by rainfall`], [`${m.share.Coal}%`, "coal, the main firm source"],
                 [`${m.share.Oil}%`, "oil, the costly balancing source"], [`${m.peak_gwh} GWh`, "highest single day on record"]];
  cards.forEach(([v, l], i) => {
    const y = 1.0 + i * 1.0;
    card(s, 7.0, y, 2.5, 0.88, `mix card ${i + 1}`);
    s.addText(v, { x: 7.15, y: y + 0.05, w: 2.2, h: 0.4, fontSize: 20, bold: true, color: C.accent2, fontFace: THEME.headFontFace, margin: 0, valign: "middle", isTextBox: true, objectName: `mix value ${i + 1}` });
    s.addText(l, { x: 7.15, y: y + 0.45, w: 2.2, h: 0.38, fontSize: 11, color: C.text1, margin: 0, valign: "top", isTextBox: true, objectName: `mix label ${i + 1}` });
  });
  s.addNotes("About 20 seconds. This is where the electricity comes from, mean daily generation by source. Hydro depends on rainfall, "
    + "coal is the firm base, and oil fills the gaps, so planners need the next day's total to decide how much of each to run. "
    + "Daily generation is used as the measure of national electricity use.");
}

// 5. Patterns
{
  const w = D.patterns.weekday, h = D.patterns.holiday;
  const s = content("Generation follows the week and holidays");
  s.addChart(pres.charts.BAR, [{ name: "Weekday", labels: w.labels, values: w.pct }], {
    x: 0.4, y: 1.05, w: 4.3, h: 3.9, barDir: "col", ...chartText(), showTitle: true,
    title: "Ordinary days vs the recent level (%)", chartColors: w.pct.map((v) => (v < 0 ? HEX.red : HEX.teal)),
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", dataLabelColor: HEX.muted,
    valAxisHidden: true, valGridLine: { style: "none" }, objectName: "weekday chart" });
  s.addChart(pres.charts.BAR, [{ name: "Holiday", labels: h.labels, values: h.pct }], {
    x: 4.9, y: 1.05, w: 4.7, h: 3.9, barDir: "bar", ...chartText(), showTitle: true,
    title: "Holidays vs the recent level (%)", chartColors: h.pct.map(() => HEX.amber), catAxisOrientation: "maxMin", catAxisLabelPos: "low",
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", dataLabelColor: HEX.muted,
    valAxisHidden: true, valGridLine: { style: "none" }, objectName: "holiday chart" });
  s.addNotes(`About 30 seconds. Sundays run ${Math.abs(w.pct[6])}% below the recent level and weekdays a few percent `
    + `above it. Holidays matter even more: the Sinhala and Tamil New Year is ${Math.abs(h.pct[0])}% below. `
    + "This is why the features describe the recent level, the same weekday in past weeks and the holiday calendar.");
}

// 5. Training procedure
{
  const s = content("Training procedure");
  // Expanding window folds, drawn to scale: years 2014.3 to 2026.9 over 4.9 inches
  const x0 = 0.5, scale = 4.9 / 12.6, at = (year) => x0 + (year - 2014.3) * scale;
  s.addText("Five expanding folds, then a locked test year", { x: 0.5, y: 0.95, w: 5.2, h: 0.3, fontSize: 14, bold: true,
    color: C.text2, margin: 0, isTextBox: true, objectName: "folds title" });
  const val = [[2021, 2022], [2022, 2023], [2023, 2024], [2024, 2025], [2025, 2025.9]];
  val.forEach(([from, to], i) => {
    const y = 1.45 + i * 0.5;
    s.addText(`Fold ${i + 1}`, { x: 0.5, y, w: 0.6, h: 0.32, fontSize: 11, color: C.text1, margin: 0, valign: "middle", isTextBox: true, objectName: `fold ${i + 1} label` });
    s.addShape(pres.shapes.RECTANGLE, { x: at(2014.3) + 0.65, y, w: (at(from) - at(2014.3)) * 0.88, h: 0.32, fill: { color: C.accent2 }, line: { color: C.accent2 }, objectName: `fold ${i + 1} train` });
    s.addShape(pres.shapes.RECTANGLE, { x: at(2014.3) + 0.65 + (at(from) - at(2014.3)) * 0.88, y, w: (to - from) * scale * 0.88, h: 0.32, fill: { color: C.accent1 }, line: { color: C.accent1 }, objectName: `fold ${i + 1} validation` });
  });
  s.addText("Locked test year", { x: 0.5, y: 3.95, w: 1.2, h: 0.32, fontSize: 11, color: C.text1, margin: 0, valign: "middle", isTextBox: true, objectName: "test label" });
  s.addShape(pres.shapes.RECTANGLE, { x: 4.57, y: 3.95, w: 0.7, h: 0.32, fill: { color: C.accent4 }, line: { color: C.accent4 }, objectName: "test block" });
  [[C.accent2, "Training days"], [C.accent1, "Validation year"], [C.accent4, "Test year, used once"]].forEach(([col, label], i) => {
    s.addShape(pres.shapes.OVAL, { x: 0.5 + i * 1.75, y: 4.62, w: 0.16, h: 0.16, fill: { color: col }, line: { color: col }, objectName: `key ${i + 1} dot` });
    s.addText(label, { x: 0.75 + i * 1.75, y: 4.55, w: 1.5, h: 0.3, fontSize: 11, color: C.text1, margin: 0, isTextBox: true, objectName: `key ${i + 1} label` });
  });
  const steps = [
    ["Target and inputs", "Generation as a ratio to the recent level, converted back to GWh. 24 selected inputs, all known two days ahead."],
    ["Tuning", "Optuna TPE, 40 trials per model. Each trial is scored by the mean error over the five folds, weak trials are stopped early."],
    ["Models", "9 complex models tuned and 5 combinations of them. Ridge, one tree and rule based forecasts are baselines only."],
    ["Selection", "Lowest validation error among complex models. A simpler model wins within one standard error."],
  ];
  steps.forEach(([head, body], i) => {
    const y = 1.0 + i * 1.0;
    numberedCircle(s, i + 1, 5.9, y, `step ${i + 1}`);
    s.addText(head, { x: 6.45, y: y - 0.03, w: 3.05, h: 0.3, fontSize: 14, bold: true, color: C.text2, margin: 0, isTextBox: true, objectName: `step ${i + 1} head` });
    s.addText(body, { x: 6.45, y: y + 0.27, w: 3.05, h: 0.7, fontSize: 11, color: C.text1, margin: 0, valign: "top", isTextBox: true, objectName: `step ${i + 1} body` });
  });
  s.addNotes("About 40 seconds. Models are scored on five expanding time ordered folds, validation years 2021 to 2025, so a model never "
    + "sees the future. Each of nine complex models gets 40 Optuna trials, scored by the mean error over the five folds. Combinations "
    + "are built from the tuned models. A fixed rule picks the final model, and the last year of data is locked and used once.");
}

// 6. Model comparison table
{
  const s = content("Model comparison on the five validation years");
  const hidden = ["weekly naive", "weekday median", "bagged trees", "adaboost", "random forest"];
  const shown = rows.filter((r) => !hidden.includes(r.key));
  const kind = (r) => (r.rank >= 4 ? "Combination" : r.rank === 3 ? "Complex" : "Baseline");
  const head = ["Model", "Type", "MAE", "RMSE", "MAPE %", "R2"].map((t, i) => ({ text: t, options: { bold: true, color: "FFFFFF", fill: { color: HEX.navy }, align: i < 2 ? "left" : "right" } }));
  const body = shown.map((r) => {
    const hit = r.key === D.selected;
    const o = (align) => ({ align, bold: hit, fill: { color: hit ? "FCEFC7" : "FFFFFF" }, color: HEX.navy });
    return [{ text: r.name.replace(" of complex models", ""), options: o("left") }, { text: kind(r), options: o("left") },
      { text: fmt(r.mae), options: o("right") }, { text: fmt(r.rmse), options: o("right") }, { text: fmt(r.mape, 1), options: o("right") },
      { text: fmt(r.r2), options: o("right") }];
  });
  s.addTable([head, ...body], { x: 0.5, y: 0.95, w: 9.0, colW: [3.6, 1.6, 0.95, 0.95, 1.0, 0.9], rowH: 0.25, fontSize: 11,
    fontFace: "Calibri", border: { type: "solid", pt: 0.5, color: HEX.grid }, valign: "middle", margin: [0, 0.08, 0, 0.08], objectName: "model table" });
  s.addText("MAE and RMSE in GWh, mean of five validation years. Five more models in notebook 05.",
    { x: 0.5, y: 4.78, w: 9.0, h: 0.25, fontSize: 10, color: HEX.muted, margin: 0, isTextBox: true, objectName: "table note" });
  s.addNotes(`About 40 seconds. Lower error is better. The combinations of complex models lead, and the selection rule picks ${best.name.toLowerCase()} `
    + `at ${fmt(best.mae)} GWh MAE, ${Math.round((1 - best.mae / ref.mae) * 100)}% below the weekday mean baseline. A single decision tree, one of the baselines, is clearly worse. `
    + "Paired Diebold Mariano tests with a Holm correction are in notebook 05.");
}

// 7b. Validation and test errors
{
  const s = content("Validation and test errors");
  const lb2 = D.leaderboard, sel = best.name.replace(" of complex models", "");
  s.addChart(pres.charts.BAR, [{ name: sel, labels: lb2.fold_years, values: lb2.by_fold[D.selected] },
    { name: "Ridge", labels: lb2.fold_years, values: lb2.by_fold["ridge"] },
    { name: "Weekday mean", labels: lb2.fold_years, values: lb2.by_fold["weekday mean"] }], {
    x: 0.3, y: 1.0, w: 5.2, h: 3.9, barDir: "col", ...chartText(), showLegend: true, legendPos: "b", legendFontSize: 10,
    legendFontFace: "+mn-lt", legendColor: HEX.muted, chartColors: [HEX.amber, "486581", HEX.grey], showValue: true,
    dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", dataLabelColor: HEX.muted, showTitle: true,
    title: "Validation error by year (MAE, GWh)", valAxisHidden: true, valGridLine: { style: "none" }, barGapWidthPct: 50, objectName: "fold chart" });
  const th = (t, i) => ({ text: t, options: { bold: true, color: "FFFFFF", fill: { color: HEX.navy }, align: i ? "right" : "left" } });
  const cell = (t, i, o = {}) => ({ text: t, options: { align: i ? "right" : "left", color: HEX.navy, fill: { color: "FFFFFF" }, ...o } });
  const v = best, t = test ? test.metrics : null;
  const valRow = ["Validation, 5 years", fmt(v.mae), fmt(v.rmse), fmt(v.mape, 1), fmt(v.r2)].map((x, i) => cell(x, i));
  const testRow = ["Test year, once", ...(t ? [fmt(t.MAE), fmt(t.RMSE), fmt(t.MAPE, 1), fmt(t.R2)] : ["to come", "", "", ""])]
    .map((x, i) => cell(x, i, t ? { bold: true } : { italic: true, color: HEX.muted }));
  s.addTable([["Data", "MAE", "RMSE", "MAPE %", "R2"].map(th), valRow, testRow], { x: 5.7, y: 1.3, w: 3.8, colW: [1.4, 0.6, 0.6, 0.7, 0.5], rowH: 0.4,
    fontSize: 11, fontFace: "Calibri", border: { type: "solid", pt: 0.5, color: HEX.grid }, valign: "middle", margin: [0, 0.06, 0, 0.06], objectName: "error table" });
  s.addText([{ text: `${sel}, MAE in GWh.`, options: { bold: true, breakLine: true } },
    { text: "Validation: five expanding folds, never shuffled, the model never sees the year it is scored on.", options: { bullet: true, breakLine: true } },
    { text: t ? "Test: refit on all development data, scored once on Dec 2025 to Dec 2026." : "Test: Dec 2025 to Dec 2026, scored once after the model is chosen.", options: { bullet: true } }],
    { x: 5.7, y: 2.9, w: 3.8, h: 1.9, fontSize: 12, color: C.text1, margin: 0, valign: "top", paraSpaceAfter: 6, isTextBox: true, objectName: "error notes" });
  s.addNotes("About 30 seconds. The chart shows the validation error for each of the five years against two baselines, so the gain is not "
    + "a one year effect. The table sets the validation error beside the test year, which is scored once on data the model never saw.");
}

// 7. Final model
{
  const s = content(`Final model: ${best.name.toLowerCase()}`);
  s.addText("Greedy ensemble selection adds, one at a time, the tuned model that most lowers the validation error. "
    + "The weights are how often each model was picked, learned on past data only in every fold.",
    { x: 0.5, y: 1.05, w: 4.4, h: 1.0, fontSize: 14, color: C.text1, margin: 0, valign: "top", isTextBox: true,
      objectName: "method text" });
  if (fin.weights) {
    const names = Object.keys(fin.weights), vals = Object.values(fin.weights);
    s.addChart(pres.charts.DOUGHNUT, [{ name: "Weight", labels: names.map((n, i) => `${n} ${Math.round(vals[i] * 100)}%`), values: vals }], {
      x: 0.4, y: 2.1, w: 4.6, h: 2.95, holeSize: 55, chartColors: [HEX.teal, HEX.amber, "486581", HEX.grey, "829AB1", "BCCCDC", "D9E2EC"],
      showLegend: true, legendPos: "r", legendFontSize: 10, legendFontFace: "+mn-lt", legendColor: HEX.muted,
      showPercent: false, showValue: false, showLabel: false, dataLabelColor: "FFFFFF", dataLabelFontSize: 10, dataLabelFontFace: "+mn-lt",
      showTitle: true, title: "Mean weight over the five validation folds", titleFontSize: 12, titleColor: HEX.navy,
      titleFontFace: "+mn-lt", objectName: "weights chart" });
  }
  const cards = test
    ? [[`${fmt(test.metrics.MAE)} GWh`, "test year mean absolute error"], [`${fmt(test.metrics.MAPE, 1)}%`, "test year mean percentage error"],
       [fmt(test.metrics.R2), "test year R squared"],
       [test.interval ? `${Math.round(test.interval.coverage * 100)}%` : "n/a",
        test.interval ? `of days inside the ${Math.round(test.interval.level * 100)}% prediction interval` : "prediction interval"]]
    : [[`${fmt(best.mae)} GWh`, "validation mean absolute error"], [fmt(fin.r2), "validation R squared, mean of five years"],
       [`${Math.round(fin.skill_vs_weekday_mean * 100)}%`, "lower error than the weekday mean baseline"]];
  cards.forEach(([v, l], i) => {
    const x = 5.3 + (i % 2) * 2.15, y = 1.05 + Math.floor(i / 2) * 1.6;
    card(s, x, y, 2.0, 1.4, `metric ${i + 1} card`);
    stat(s, v, l, x + 0.15, y + 0.12, 1.75, false, `metric ${i + 1}`, 24);
  });
  if (!test) {
    s.addText("Test year results are added when notebook 07 has run.", { x: 7.45, y: 2.75, w: 2.0, h: 1.1, fontSize: 12,
      italic: true, color: C.text1, margin: 0, valign: "middle", isTextBox: true, objectName: "test note" });
  }
  s.addNotes("About 35 seconds. The final model is a weighted combination of the tuned models, chosen by greedy "
    + "ensemble selection. " + (test ? `On the locked test year it is off by ${fmt(test.metrics.MAE)} GWh on average.`
    : `On the validation years it explains ${Math.round(fin.r2 * 100)}% of the day to day variation.`));
}

// 8. Explainability
{
  const s = content("Explainability: what drives each forecast");
  if (ex) {
    s.addChart(pres.charts.BAR, [{ name: "MAE rise", labels: ex.importance.labels, values: ex.importance.gwh }], {
      x: 0.3, y: 0.95, w: 5.6, h: 4.2, barDir: "bar", ...chartText(), catAxisOrientation: "maxMin", showTitle: true,
      title: "Rise in test error when a feature group is shuffled (GWh)", catAxisLabelPos: "low", chartColors: ex.importance.gwh.map(() => HEX.teal),
      showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", dataLabelColor: HEX.muted,
      valAxisHidden: true, valGridLine: { style: "none" }, objectName: "importance chart" });
    card(s, 6.2, 1.05, 3.3, 3.9, "example card");
    s.addText([{ text: `Example: ${ex.example.date}`, options: { bold: true, breakLine: true } },
               { text: `Forecast ${fmt(ex.example.forecast)} GWh`, options: { breakLine: true } },
               ...ex.example.lines.map((l, i) => ({ text: l, options: { bullet: true, breakLine: i < ex.example.lines.length - 1 } }))],
      { x: 6.4, y: 1.2, w: 2.95, h: 3.6, fontSize: 14, color: C.text1, margin: 0, valign: "top", paraSpaceAfter: 6,
        isTextBox: true, objectName: "example text" });
  } else {
    const parts = [
      ["Global: grouped permutation importance", "Each group of related features is shuffled across days of the test year. The rise in error shows how much the model relies on it, in GWh."],
      ["Local: drivers of one forecast", "Each group of the forecast day is swapped for its values on ordinary days. The change in the forecast is that group's contribution, shown in plain language in the app."],
      ["Model agnostic", "Both methods only call the model's predict, so they explain the whole ensemble, not one member."],
    ];
    parts.forEach(([head, body], i) => {
      const y = 1.15 + i * 1.25;
      numberedCircle(s, i + 1, 0.5, y, `method ${i + 1}`);
      s.addText(head, { x: 1.1, y: y - 0.05, w: 8.3, h: 0.35, fontSize: 16, bold: true, color: C.text2, margin: 0,
                        isTextBox: true, objectName: `method ${i + 1} head` });
      s.addText(body, { x: 1.1, y: y + 0.3, w: 8.3, h: 0.75, fontSize: 14, color: C.text1, margin: 0, valign: "top",
                        isTextBox: true, objectName: `method ${i + 1} body` });
    });
  }
  s.addNotes("About 30 seconds. Explanations are model agnostic, so they cover the whole ensemble. Globally, shuffling "
    + "a group of features and measuring the rise in error shows what the model relies on. Locally, the app tells "
    + "the user which factors raised or lowered a given day's forecast.");
}

// 9. App, limitations and next steps
{
  const s = content("App, limitations and next steps");
  const cols = [
    ["Streamlit app", ["Pick a day, get the forecast in GWh and MWh", "Prediction interval and comparison with last week and last year", "Top drivers of the forecast in plain language"]],
    ["Limitations", ["No weather inputs yet", "National total only, not regional or hourly", "Sudden outages and restrictions cannot be foreseen"]],
    ["Next steps", ["Add weather forecasts as inputs", "Extend to hourly demand", "Monitor live errors and retrain on a schedule"]],
  ];
  cols.forEach(([head, items], i) => {
    const x = 0.5 + i * 3.05;
    card(s, x, 1.05, 2.85, 3.3, `${head} card`);
    numberedCircle(s, i + 1, x + 0.2, 1.2, head);
    s.addText(head, { x: x + 0.75, y: 1.22, w: 2.0, h: 0.4, fontSize: 16, bold: true, color: C.text2, margin: 0,
                      isTextBox: true, objectName: `${head} head` });
    s.addText(items.map((t, j) => ({ text: t, options: { bullet: true, breakLine: j < items.length - 1 } })),
      { x: x + 0.2, y: 1.8, w: 2.5, h: 2.45, fontSize: 14, color: C.text1, margin: 0, valign: "top",
        paraSpaceAfter: 8, isTextBox: true, objectName: `${head} items` });
  });
  s.addText(`Code: github.com/Dinusha-Ekanayake/LankaGrid-Forecast${D.app_url ? `   |   App: ${D.app_url}` : ""}`,
    { x: 0.5, y: 4.55, w: 9.0, h: 0.35, fontSize: 12, color: C.accent2, margin: 0, isTextBox: true, objectName: "links" });
  s.addNotes("About 25 seconds, then a one minute live demo of the deployed app. The app turns the model into a daily tool. The main limits are "
    + "the missing weather inputs and events nobody can foresee from past data. Next steps are weather inputs, "
    + "hourly demand and scheduled retraining. Thank you.");
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  if (APPLY_THEME) {
    const { applyTheme } = require(APPLY_THEME);
    await applyTheme(OUT, THEME);
  }
  console.log(`wrote ${OUT}`);
})();
