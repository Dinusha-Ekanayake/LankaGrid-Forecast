// Builds LankaGrid_Forecast.pptx from deck_data.json (scripts/presentation_data.py).
// Usage: node make_deck.js <path to the pptx skill's scripts/apply_theme.js>
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const D = JSON.parse(fs.readFileSync(path.join(__dirname, "deck_data.json"), "utf8"));
const OUT = path.join(__dirname, "LankaGrid_Forecast.pptx");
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

// 4. Patterns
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

// 5. Method
{
  const s = content("One protocol for every model");
  const steps = [
    [`${D.features} features`, "Recent level, same weekday, last year, season, holidays, elections"],
    [`${D.folds} expanding folds`, "Validation years 2021 to 2025, never shuffled"],
    ["Optuna tuning", "40 trials per model, early stopping of weak trials"],
    ["Selection rule", "Lowest error among complex models, simpler wins within one standard error"],
    ["Locked test year", "Dec 2025 to Dec 2026, evaluated once"],
  ];
  const w = 1.62, gap = 0.215;
  steps.forEach(([head, body], i) => {
    const x = 0.5 + i * (w + gap);
    card(s, x, 1.35, w, 2.55, `step ${i + 1} card`);
    numberedCircle(s, i + 1, x + 0.15, 1.5, `step ${i + 1}`);
    s.addText(head, { x: x + 0.15, y: 2.05, w: w - 0.3, h: 0.6, fontSize: 15, bold: true, color: C.text2, margin: 0,
                      valign: "top", isTextBox: true, objectName: `step ${i + 1} head` });
    s.addText(body, { x: x + 0.15, y: 2.65, w: w - 0.3, h: 1.15, fontSize: 12, color: C.text1, margin: 0,
                      valign: "top", isTextBox: true, objectName: `step ${i + 1} body` });
    if (i < steps.length - 1) {
      s.addShape(pres.shapes.RIGHT_TRIANGLE, { x: x + w + 0.05, y: 2.5, w: 0.12, h: 0.24, rotate: 0,
        fill: { color: C.accent3 }, line: { color: C.accent3 }, flipV: false, objectName: `arrow ${i + 1}` });
    }
  });
  s.addText("Same folds, features, target and trial budget for all models. Classical machine learning only: no neural networks, no ARIMA.",
    { x: 0.5, y: 4.25, w: 9.0, h: 0.6, fontSize: 14, color: C.text1, margin: 0, isTextBox: true, objectName: "protocol note" });
  s.addNotes("About 35 seconds. Every model gets the same features, the same five time ordered folds and the same "
    + "tuning budget. The model is chosen by a fixed rule written before the results, and the last year of data is "
    + "locked away and used exactly once for the final test.");
}

// 6. Model comparison
{
  const s = content(`Model comparison: ${rows.length} candidates`);
  const colour = (r) => (r.key === D.selected ? HEX.amber : r.rank >= 4 ? HEX.teal : r.rank === 3 ? "486581" : HEX.grey);
  s.addChart(pres.charts.BAR, [{ name: "MAE", labels: rows.map((r) => r.name.replace(" of complex models", "")),
    values: rows.map((r) => r.mae) }], {
    x: 0.3, y: 0.95, w: 6.3, h: 4.2, barDir: "bar", ...chartText(), catAxisOrientation: "maxMin",
    chartColors: rows.map(colour), showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00",
    dataLabelColor: HEX.muted, valAxisHidden: true, valGridLine: { style: "none" }, barGapWidthPct: 40,
    catAxisLabelFontSize: 10, dataLabelFontSize: 10, objectName: "leaderboard chart" });
  const legend = [[HEX.amber, "Selected model"], [HEX.teal, "Combinations of complex models"],
                  ["486581", "Tuned complex models"], [HEX.grey, "Baselines"]];
  legend.forEach(([col, label], i) => {
    s.addShape(pres.shapes.OVAL, { x: 6.85, y: 1.1 + i * 0.32, w: 0.16, h: 0.16, fill: { color: col },
                                    line: { color: col }, objectName: `legend ${i + 1} dot` });
    s.addText(label, { x: 7.1, y: 1.03 + i * 0.32, w: 2.4, h: 0.3, fontSize: 11, color: C.text1, margin: 0,
                       isTextBox: true, objectName: `legend ${i + 1} label` });
  });
  card(s, 6.8, 2.5, 2.7, 2.45, "result card");
  stat(s, `${fmt(best.mae)} GWh`, `mean absolute error of ${best.name.toLowerCase()}`, 7.0, 2.6, 2.4, false, "selected mae");
  stat(s, `${Math.round((1 - best.mae / ref.mae) * 100)}% lower`, `error than the weekday mean baseline (${fmt(ref.mae)} GWh)`,
       7.0, 3.7, 2.4, false, "improvement");
  s.addNotes(`About 40 seconds. Lower is better. All ${rows.length} candidates were tuned and scored on the same five `
    + `validation years. The combinations of complex models come out on top, and the selection rule picks ${best.name.toLowerCase()} `
    + `at ${fmt(best.mae)} GWh, ${Math.round((1 - best.mae / ref.mae) * 100)}% below the weekday mean baseline. `
    + "Paired Diebold Mariano tests with a Holm correction are in notebook 05.");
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
      showTitle: true, title: "Mean weight of each model", titleFontSize: 12, titleColor: HEX.navy,
      titleFontFace: "+mn-lt", objectName: "weights chart" });
  }
  const cards = test
    ? [[`${fmt(test.metrics.MAE)} GWh`, "test year mean absolute error"], [`${fmt(test.metrics.MAPE, 1)}%`, "test year mean percentage error"],
       [fmt(test.metrics.R2), "test year R squared"],
       [test.interval ? `${Math.round(test.interval.coverage * 100)}%` : "n/a",
        test.interval ? `of days inside the ${Math.round(test.interval.level * 100)}% prediction interval` : "prediction interval"]]
    : [[`${fmt(best.mae)} GWh`, "validation mean absolute error"], [fmt(fin.r2), "validation R squared, mean of five years"],
       [`${Math.round(fin.skill_vs_weekday_mean * 100)}%`, "skill over the weekday mean baseline"]];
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
      title: "Rise in test error when a feature group is shuffled (GWh)", chartColors: ex.importance.gwh.map(() => HEX.teal),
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
