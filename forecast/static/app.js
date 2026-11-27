const byId = id => document.getElementById(id);
const number = new Intl.NumberFormat("ru-RU", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const signedNumber = new Intl.NumberFormat("ru-RU", {
  minimumFractionDigits: 2,
  maximumFractionDigits: 2,
  signDisplay: "exceptZero",
});
const dateFormat = new Intl.DateTimeFormat("ru-RU", { dateStyle: "long" });
const targets = [
  { key: "P_in", name: "Входное", chart: "chart-inlet", color: "#235cce", band: "rgba(35,92,206,.13)" },
  { key: "P_out", name: "Выходное", chart: "chart-outlet", color: "#00796c", band: "rgba(0,121,108,.12)" },
];
let activeRows = null;
let activeRequest = null;

const fmt = value => value == null ? "—" : number.format(value);

function status(message = "", error = false) {
  byId("status").textContent = message;
  byId("status").classList.toggle("error", error);
}

function showResult(result, modelName) {
  const date = dateFormat.format(new Date(result.date + "T12:00:00"));
  byId("result-title").textContent = result.station + " · " + date;
  byId("result-info").textContent = modelName + " · 24 часа · расчёт за " + fmt(result.seconds * 1000) + " мс";
  const metrics = byId("metrics");
  metrics.replaceChildren();
  for (const { key, name } of targets) {
    const score = result.metrics[key];
    if (!score.points) continue;
    const item = document.createElement("span");
    item.className = "metric";
    item.textContent = name + " · MAPE " + fmt(score.mape) + "% · MAE " + fmt(score.mae);
    metrics.append(item);
  }
  if (!metrics.childElementCount) {
    metrics.textContent = "За эти сутки пока нет фактических замеров.";
  }

  const body = byId("forecast-rows");
  body.replaceChildren();
  for (const item of result.rows) {
    const row = body.insertRow();
    const hour = document.createElement("th");
    hour.scope = "row";
    hour.textContent = item.DateTime.slice(11, 16) + (item.source === "interpolated" ? " *" : "");
    if (item.source === "interpolated") hour.classList.add("interpolated");
    row.append(hour);
    for (const { key } of targets) {
      const forecast = item[key];
      const actual = item[key + "_actual"];
      row.insertCell().textContent = fmt(forecast);
      row.insertCell().textContent = fmt(actual);
      const deviation = row.insertCell();
      deviation.className = "deviation";
      deviation.textContent = Number.isFinite(actual) ? signedNumber.format(forecast - actual) : "—";
    }
  }
  byId("results").hidden = false;
  activeRows = result.rows;
  drawCharts();
}

function drawCharts() {
  if (!activeRows) return;
  for (const target of targets) drawChart(activeRows, target);
}

function drawChart(rows, { key, chart, color, band }) {
  const canvas = byId(chart);
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  if (!width || !height) return;
  const dpi = window.devicePixelRatio || 1;
  canvas.width = width * dpi;
  canvas.height = height * dpi;
  const ctx = canvas.getContext("2d");
  ctx.scale(dpi, dpi);
  const values = rows.flatMap(row => [
    row[key], row[key + "_lower"], row[key + "_upper"], row[key + "_actual"],
  ]).filter(Number.isFinite);
  const smallest = Math.min(...values);
  const largest = Math.max(...values);
  const margin = Math.max((largest - smallest) * .08, .2);
  const low = smallest - margin;
  const high = largest + margin;
  const left = 48;
  const right = width - 21;
  const top = 9;
  const bottom = height - 29;
  const x = hour => left + (right - left) * hour / 23;
  const y = value => bottom - (bottom - top) * (value - low) / (high - low);
  ctx.font = "12px system-ui";
  ctx.fillStyle = "#526279";
  ctx.strokeStyle = "#e1e8f0";
  ctx.textAlign = "right";
  for (let i = 0; i <= 5; i++) {
    const value = low + (high - low) * i / 5;
    ctx.beginPath();
    ctx.moveTo(left, y(value));
    ctx.lineTo(right, y(value));
    ctx.stroke();
    ctx.fillText(fmt(value), left - 7, y(value) + 4);
  }
  ctx.textAlign = "center";
  const ticks = width < 550 ? [0, 6, 12, 18, 23] : [0, 3, 6, 9, 12, 15, 18, 21, 23];
  for (const hour of ticks) {
    ctx.fillText(String(hour).padStart(2, "0") + ":00", x(hour), bottom + 18);
  }
  ctx.beginPath();
  rows.forEach((row, hour) => ctx.lineTo(x(hour), y(row[key + "_upper"])));
  for (let hour = rows.length - 1; hour >= 0; hour--) {
    ctx.lineTo(x(hour), y(rows[hour][key + "_lower"]));
  }
  ctx.closePath();
  ctx.fillStyle = band;
  ctx.fill();

  ctx.beginPath();
  rows.forEach((row, hour) => ctx.lineTo(x(hour), y(row[key])));
  ctx.strokeStyle = color;
  ctx.lineWidth = 2.3;
  ctx.stroke();
  for (const [hour, row] of rows.entries()) {
    const actual = row[key + "_actual"];
    if (actual == null) continue;
    ctx.beginPath();
    ctx.arc(x(hour), y(actual), 3.3, 0, 2 * Math.PI);
    ctx.fillStyle = "white";
    ctx.fill();
    ctx.lineWidth = 1.8;
    ctx.stroke();
  }
}

async function initialize() {
  const response = await fetch("/api/stations");
  if (!response.ok) throw new Error("Не удалось загрузить список станций.");
  const { stations, default_date, models = { catboost: "CatBoost" } } = await response.json();
  for (const station of stations) byId("station").add(new Option(station, station));
  for (const [key, name] of Object.entries(models)) byId("model").add(new Option(name, key));
  byId("date").value = default_date;
}

byId("forecast-form").addEventListener("submit", async event => {
  event.preventDefault();
  const submit = byId("submit");
  submit.disabled = true;
  status("Строим прогноз…");
  const model = byId("model").selectedOptions[0];
  const query = new URLSearchParams({
    station: byId("station").value,
    date: byId("date").value,
    model: model.value,
  });
  const file = byId("history").files[0];
  if (file) query.set("filename", file.name);
  const options = { method: "POST", body: file };
  try {
    const response = await fetch("/api/forecast?" + query, options);
    const result = await response.json();
    if (!response.ok) throw new Error(result.error);
    showResult(result, model.textContent);
    activeRequest = { query, options, filename: "pressure-" + result.station.slice(3) + "-" + result.date + ".csv" };
    status();
  } catch (error) {
    byId("results").hidden = true;
    activeRows = null;
    activeRequest = null;
    status(error.message || "Не удалось построить прогноз.", true);
  } finally {
    submit.disabled = false;
  }
});

byId("download").addEventListener("click", async () => {
  if (!activeRequest) return;
  const { query, options, filename } = activeRequest;
  try {
    const response = await fetch("/api/export?" + query, options);
    if (!response.ok) throw new Error((await response.json()).error);
    const url = URL.createObjectURL(await response.blob());
    const link = document.createElement("a");
    link.href = url;
    link.download = filename;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  } catch (error) {
    status(error.message || "Не удалось скачать файл.", true);
  }
});

const chartObserver = new ResizeObserver(drawCharts);
for (const { chart } of targets) chartObserver.observe(byId(chart));
initialize().catch(error => status(error.message, true));
