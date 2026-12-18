/* Reads a JSON array of [line, previous, next] on stdin, prints the browser scorer's output. */
const fs = require("fs");
const scorer = require("../docs/scorer.js");
const model = JSON.parse(fs.readFileSync(__dirname + "/../docs/model.json", "utf8"));
const triples = JSON.parse(fs.readFileSync(0, "utf8"));
process.stdout.write(JSON.stringify(
  triples.map(([line, prev, next]) => scorer.score(model, line, prev, next).probs)));
