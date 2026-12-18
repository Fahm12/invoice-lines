(function () {
  "use strict";

  var NAMES = { title: "عنوان", header: "بيانات", item: "صنف", totals: "إجمالي", footer: "تذييل" };
  var input = document.getElementById("input");
  var summary = document.getElementById("summary");
  var results = document.getElementById("results");
  var check = document.getElementById("check");
  var model = null;

  fetch("model.json")
    .then(function (r) { return r.json(); })
    .then(function (data) {
      model = data;
      var trained = document.getElementById("trained");
      if (trained && data.trained_on) trained.textContent = data.trained_on.toLocaleString("en-US");
      run();
    })
    .catch(function () {
      results.innerHTML = '<p class="hint">تعذّر تحميل النموذج. افتح الصفحة من السيرفر لا من الملف.</p>';
    });

  function esc(text) {
    return text.replace(/[&<>"]/g, function (ch) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[ch];
    });
  }

  function lastAmount(line) {
    var text = line.replace(/[\u0660-\u0669]/g, function (d) { return String(d.charCodeAt(0) - 0x0660); })
      .replace(/\u066c/g, ",").replace(/\u066b/g, ".");
    var nums = text.match(/\d[\d,]*(?:\.\d+)?/g);
    if (!nums) return null;
    var value = parseFloat(nums[nums.length - 1].replace(/,/g, ""));
    return isNaN(value) ? null : value;
  }

  function run() {
    if (!model) return;
    var lines = input.value.split("\n").map(function (l) { return l.trim(); }).filter(Boolean);
    var counts = {};
    var items = 0;
    var totals = 0;
    var rows = lines.map(function (line, i) {
      var out = window.InvoiceScorer.score(model, line, lines[i - 1] || "", lines[i + 1] || "");
      counts[out.label] = (counts[out.label] || 0) + 1;
      if (out.label === "item") items += lastAmount(line) || 0;
      if (out.label === "totals") totals += lastAmount(line) || 0;
      var pct = Math.round(out.confidence * 100);
      return '<tr><td class="line">' + esc(line) + "</td>" +
        '<td><span class="chip c-' + out.label + '">' + NAMES[out.label] + "</span></td>" +
        '<td class="conf">' + pct + '%<div class="bar"><span style="width:' + pct + '%"></span></div></td></tr>';
    });

    summary.innerHTML = Object.keys(NAMES).filter(function (k) { return counts[k]; })
      .map(function (k) { return '<span class="pill">' + NAMES[k] + " <b>" + counts[k] + "</b></span>"; })
      .join("");

    results.innerHTML = rows.length
      ? '<table><thead><tr><th>السطر</th><th>الحكم</th><th>الثقة</th></tr></thead><tbody>' + rows.join("") + "</tbody></table>"
      : "";

    var diff = items - totals;
    if (items > 0 && totals > 0) {
      var near = Math.abs(diff) < 0.02;
      check.className = "check " + (near ? "ok" : "warn");
      check.textContent = near
        ? "مجموع سطور الأصناف " + items.toFixed(2) + " يطابق مجموع سطور الإجمالي."
        : "مجموع سطور الأصناف " + items.toFixed(2) + " ومجموع سطور الإجمالي " + totals.toFixed(2) +
          ". الفرق طبيعي إذا كان في خصم أو شحن أو ضريبة، وغير طبيعي إذا لم يكن.";
    } else {
      check.className = "";
      check.textContent = "";
    }
  }

  document.getElementById("run").addEventListener("click", run);
  document.getElementById("clear").addEventListener("click", function () {
    input.value = "";
    summary.innerHTML = "";
    results.innerHTML = "";
    check.textContent = "";
    input.focus();
  });
})();
