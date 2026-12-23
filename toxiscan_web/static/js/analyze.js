/* ToxiScan analyse page: character counter, script hint, loading state, and tab-only history. Vanilla JS, no dependencies. */
(function () {
  "use strict";
  var form = document.getElementById("analyze-form");
  if (!form) return;

  var MAX = parseInt(form.dataset.max, 10) || 2000;
  var text = document.getElementById("id_text");
  var count = document.getElementById("text-count");
  var meta = count.parentNode;
  var hint = document.getElementById("script-hint");
  var btn = document.getElementById("submit-btn");
  var busy = document.getElementById("busy");

  function length() { return Array.from(text.value).length; }          // code points, like Python's len()
  function selectedModel() { var r = form.querySelector('input[name="model"]:checked'); return r ? r.value : null; }

  function letters(re) { var m = text.value.match(re); return m ? m.length : 0; }
  function scriptHint(model) {
    var bn = letters(/[\u0980-\u09E5\u09F0-\u09FF]/g), lat = letters(/[A-Za-z]/g);
    if (!model || (bn === 0 && lat === 0)) return "";
    if (model === "A" && bn > 0) return "Model A is built for Banglish (Latin letters). This text contains Bangla script, so its result would be unreliable.";
    if (model === "B" && bn === 0) return "Model B reads Bangla script only and will refuse text with no Bangla letters. Use Model A or C for Banglish.";
    if (model === "B" && lat > 0) return "Model B is not designed for mixed script; Latin letters inside Bangla text add a model warning.";
    if (model === "C" && bn > 0 && lat > 0) return "Mixed script: Model C will score it but flags it, as this case has little evidence behind it.";
    return "";
  }

  function refresh() {
    var n = length(), over = n > MAX;
    count.textContent = n.toLocaleString("en") + " / " + MAX.toLocaleString("en") + (over ? " (too long: shorten the text to analyse it)" : "");
    meta.classList.toggle("is-over", over);
    btn.disabled = over;
    var msg = scriptHint(selectedModel());
    hint.textContent = msg; hint.hidden = !msg; hint.classList.toggle("note--caution", !!msg);
  }
  text.addEventListener("input", refresh);
  form.addEventListener("change", refresh);
  refresh();

  form.addEventListener("submit", function (e) {
    if (length() > MAX) { e.preventDefault(); text.focus(); return; }
    busy.hidden = false;
    setTimeout(function () { btn.disabled = true; btn.textContent = "Analysing…"; }, 0);
  });
  window.addEventListener("pageshow", function () { busy.hidden = true; btn.textContent = "Analyse"; refresh(); });   // back button

  var result = document.getElementById("result");
  if (result) result.focus({ preventScroll: false });

  /* History: kept in this tab only (sessionStorage). Stores model, outcome and probability; never the text. */
  var KEY = "toxiscan.history.v1", box = document.getElementById("history"), list = document.getElementById("history-list");
  function load() { try { return JSON.parse(sessionStorage.getItem(KEY) || "[]"); } catch (e) { return []; } }
  function save(items) { try { sessionStorage.setItem(KEY, JSON.stringify(items.slice(-20))); } catch (e) { /* storage unavailable: ignore */ } }
  var payload = document.getElementById("history-data");
  if (payload) {
    try { var d = JSON.parse(payload.textContent); d.t = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }); var all = load(); all.push(d); save(all); } catch (e) { /* ignore */ }
  }
  var LABEL = { toxic: "Predicted toxic", non_toxic: "Predicted non-toxic", not_analysed: "Not analysed" };
  function render() {
    var items = load().reverse();
    list.textContent = "";
    items.forEach(function (it) {
      var li = document.createElement("li");
      li.textContent = it.t + " · Model " + it.model + " · " + (LABEL[it.state] || "Not analysed") +
        (it.p ? " · probability " + it.p : "") + " · " + it.chars + " characters";
      list.appendChild(li);
    });
    box.hidden = items.length === 0;
  }
  document.getElementById("history-clear").addEventListener("click", function () { try { sessionStorage.removeItem(KEY); } catch (e) {} render(); });
  render();
})();
