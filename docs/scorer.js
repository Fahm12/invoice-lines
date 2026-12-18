/* Line classifier: the same tokens and the same arithmetic as src/features.py.
   Kept in one place so the browser and the tests cannot disagree. */
(function (root) {
  "use strict";

  var WORD_RE = /[\u0621-\u063A\u0641-\u064A\u0671-\u06D3]+|[A-Za-z]+/g;
  var NUM_RE = /\d[\d,]*(?:\.\d+)?/g;
  var KEEP_RE = /[\u0621-\u063A\u0641-\u064A\u0671-\u06D3A-Za-z0-9.,:%]/g;
  var DATE_ISO = /\d{4}-\d{2}-\d{2}/;
  var DATE_DMY = /\d{1,2}\/\d{1,2}\/\d{4}/;
  var ENDS_NUM = /\d[\d,]*(?:\.\d+)?$/;
  var AR_DIGIT = /[\u0660-\u0669]/;

  function normalize(text) {
    var out = "";
    for (var i = 0; i < text.length; i++) {
      var code = text.charCodeAt(i);
      if (code >= 0x0660 && code <= 0x0669) out += String(code - 0x0660);
      else if (code === 0x066c) out += ",";
      else if (code === 0x066b) out += ".";
      else if (code === 0x066a) out += "%";
      else out += text[i];
    }
    return out.replace(/\s+/g, " ").trim();
  }

  function matches(re, text) {
    re.lastIndex = 0;
    return text.match(re) || [];
  }

  function codePointLength(text) {
    var n = 0;
    for (var i = 0; i < text.length; i++) {
      var code = text.charCodeAt(i);
      if (code >= 0xd800 && code <= 0xdbff) i++;
      n++;
    }
    return n;
  }

  function formatTokens(text, original) {
    var nums = matches(NUM_RE, text);
    var nwords = matches(WORD_RE, text).length;
    var tokens = [
      text.indexOf("%") >= 0 ? "fmt:has_percent" : "fmt:no_percent",
      "fmt:nnum=" + Math.min(nums.length, 6),
      "fmt:nwords=" + Math.min(nwords, 10),
      text.indexOf(":") >= 0 ? "fmt:has_colon" : "fmt:no_colon",
      text.indexOf("/") >= 0 ? "fmt:has_slash" : "fmt:no_slash",
      text.indexOf("-") >= 0 ? "fmt:has_dash" : "fmt:no_dash",
      AR_DIGIT.test(original) ? "fmt:arabic_digits" : "fmt:latin_digits"
    ];
    var first = text.length ? text.charCodeAt(0) : 0;
    tokens.push(first >= 0x0621 && first <= 0x06d3 ? "fmt:starts_arabic" : "fmt:starts_other");
    tokens.push(DATE_ISO.test(text) || DATE_DMY.test(text) ? "fmt:date" : "fmt:no_date");
    tokens.push(nums.length && ENDS_NUM.test(text) ? "fmt:ends_number" : "fmt:ends_text");
    var length = codePointLength(text);
    tokens.push(length < 18 ? "fmt:len=short" : length < 40 ? "fmt:len=med" : "fmt:len=long");
    return tokens;
  }

  function charNgrams(text, low, high) {
    var compact = matches(KEEP_RE, text).join("");
    var out = [];
    for (var n = low; n <= high; n++) {
      for (var i = 0; i + n <= compact.length; i++) out.push(compact.substr(i, n));
    }
    return out;
  }

  function tokens(line) {
    var text = normalize(line);
    var out = [];
    matches(WORD_RE, text).forEach(function (w) { out.push("w:" + w); });
    charNgrams(text, 2, 4).forEach(function (g) { out.push("c:" + g); });
    formatTokens(text, line).forEach(function (t) { out.push(t); });
    return out;
  }

  function withContext(line, prev, next) {
    var out = tokens(line);
    tokens(prev || "").forEach(function (t) { out.push("p:" + t); });
    tokens(next || "").forEach(function (t) { out.push("n:" + t); });
    return out;
  }

  function buildIndex(model) {
    if (!model._index) {
      model._index = Object.create(null);
      for (var i = 0; i < model.features.length; i++) model._index[model.features[i]] = i;
    }
    return model._index;
  }

  function score(model, line, prev, next) {
    var index = buildIndex(model);
    var list = withContext(line, prev, next);
    var size = model.features.length;
    var counts = new Float64Array(size);
    for (var i = 0; i < list.length; i++) {
      var pos = index[list[i]];
      if (pos !== undefined) counts[pos] += 1;
    }
    var norm = 0;
    var vector = new Float64Array(size);
    for (var j = 0; j < size; j++) {
      if (counts[j] > 0) {
        vector[j] = (1 + Math.log(counts[j])) * model.idf[j];
        norm += vector[j] * vector[j];
      }
    }
    norm = Math.sqrt(norm);
    var logits = model.classes.map(function (_, c) { return model.intercept[c]; });
    for (var k = 0; k < size; k++) {
      if (!vector[k]) continue;
      var x = vector[k] / norm;
      for (var c = 0; c < logits.length; c++) logits[c] += model.coef[c][k] * x;
    }
    var top = Math.max.apply(null, logits);
    var sum = 0;
    var exps = logits.map(function (z) { var e = Math.exp(z - top); sum += e; return e; });
    var probs = {};
    var best = 0;
    model.classes.forEach(function (name, c) {
      probs[name] = exps[c] / sum;
      if (probs[name] > probs[model.classes[best]]) best = c;
    });
    return { label: model.classes[best], confidence: probs[model.classes[best]], probs: probs };
  }

  var api = { normalize: normalize, tokens: tokens, withContext: withContext, score: score };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  root.InvoiceScorer = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
