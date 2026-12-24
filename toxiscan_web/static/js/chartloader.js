/* ToxiScan charts. Every chart is drawn from a Django JSON endpoint (data-chart-url) with the vendored Chart.js.
   No inline HTML is built from data: text is set with textContent only. */
(function () {
  "use strict";
  var canvases = Array.prototype.slice.call(document.querySelectorAll("canvas[data-chart-url]"));
  if (!canvases.length) return;

  function note(canvas, message) {
    var p = document.createElement("p");
    p.className = "note note--caution"; p.setAttribute("role", "status"); p.textContent = message;
    canvas.parentNode.replaceChild(p, canvas);
  }
  if (typeof Chart === "undefined") { canvases.forEach(function (c) { note(c, "The chart library could not be loaded. The data is available in the table below the chart."); }); return; }

  var reduce = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  Chart.defaults.font.family = getComputedStyle(document.body).fontFamily;
  Chart.defaults.color = "#1d2636";
  if (reduce) Chart.defaults.animation = false;

  var PALETTE = ["#14233f", "#1f6f78", "#b7791f", "#a14a7f"];
  var OUTCOME = { toxic: "#9a2f2f", non_toxic: "#1f6f78", not_analysed: "#8a93a3" };

  function stacked(json) {
    var total = 0;
    var sets = json.datasets.map(function (d, i) {
      d.data.forEach(function (n) { total += n; });
      return { label: d.label, data: d.data, backgroundColor: OUTCOME[d.key] || PALETTE[i % PALETTE.length] };
    });
    if (!total) return null;
    return { type: "bar", data: { labels: json.labels, datasets: sets },
             options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { position: "bottom" } },
                        scales: { x: { stacked: true }, y: { stacked: true, beginAtZero: true, ticks: { precision: 0 }, title: { display: true, text: "analyses" } } } } };
  }

  function fillTable(figure, table) {
    var el = figure.querySelector("table[data-table]");
    if (!el || !table || !table.rows) return;
    var body = el.tBodies[0]; body.textContent = "";
    table.rows.forEach(function (row) {
      var tr = document.createElement("tr");
      row.forEach(function (cell) { var td = document.createElement("td"); td.textContent = cell; tr.appendChild(td); });
      body.appendChild(tr);
    });
  }

  function addCategoryControls(figure, chart) {
    var box = figure.querySelector("[data-controls]"); if (!box) return;
    var group = document.createElement("div"); group.className = "chart__checks"; group.setAttribute("role", "group"); group.setAttribute("aria-label", "Models shown");
    chart.data.datasets.forEach(function (ds, i) {
      var label = document.createElement("label"); label.className = "check";
      var input = document.createElement("input"); input.type = "checkbox"; input.checked = true;
      input.addEventListener("change", function () { chart.setDatasetVisibility(i, input.checked); chart.update(); });
      var swatch = document.createElement("span"); swatch.className = "swatch"; swatch.style.background = ds.backgroundColor; swatch.setAttribute("aria-hidden", "true");
      label.appendChild(input); label.appendChild(swatch); label.appendChild(document.createTextNode(" " + ds.label));
      group.appendChild(label);
    });
    box.appendChild(group);
  }

  function addRobustnessControls(figure, chart, url) {
    var box = figure.querySelector("[data-controls]"); if (!box) return;
    var label = document.createElement("label"); label.className = "select"; label.textContent = "Kind of noise ";
    var select = document.createElement("select");
    [["SYN", "Spelling variants (SYN)"], ["TYP", "Typing errors (TYP)"]].forEach(function (o) {
      var opt = document.createElement("option"); opt.value = o[0]; opt.textContent = o[1]; select.appendChild(opt);
    });
    label.appendChild(select); box.appendChild(label);
    var text = figure.querySelector(".chart__text"); if (text) text.setAttribute("aria-live", "polite");
    select.addEventListener("change", function () {
      fetch(url + "?condition=" + encodeURIComponent(select.value), { credentials: "same-origin", headers: { Accept: "application/json" } })
        .then(function (r) { if (!r.ok) throw new Error("HTTP " + r.status); return r.json(); })
        .then(function (json) {
          if (!json.available) return;
          chart.data.labels = json.config.data.labels; chart.data.datasets = json.config.data.datasets; chart.update();
          if (text) text.textContent = json.text;
          var heading = figure.querySelector("h3"); if (heading) heading.textContent = json.title;   // the headline must match the view shown
          fillTable(figure, json.table);
        })
        .catch(function () { if (text) text.textContent = "The other view could not be loaded. Please try again."; });
    });
  }

  canvases.forEach(function (canvas) {
    var url = canvas.dataset.chartUrl, kind = canvas.dataset.chartKind, figure = canvas.closest("figure");
    fetch(url, { credentials: "same-origin", headers: { Accept: "application/json" } })
      .then(function (r) { if (!r.ok) throw new Error("HTTP " + r.status); return r.json(); })
      .then(function (json) {
        var config;
        if (kind === "story") { if (!json.available) { note(canvas, json.reason || "This chart is not available."); return; } config = json.config; }
        else { config = stacked(json); if (!config) { note(canvas, "There is nothing to chart yet."); return; } }
        var chart = new Chart(canvas.getContext("2d"), config);
        var slug = figure && figure.dataset.slug;
        if (slug === "category-f1") addCategoryControls(figure, chart);
        if (slug === "robustness") addRobustnessControls(figure, chart, url);
      })
      .catch(function () { note(canvas, "The chart could not be loaded. Please reload the page."); });
  });
})();
