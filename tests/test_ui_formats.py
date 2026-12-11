import re
import shutil
import subprocess
from pathlib import Path

import unittest


class FormatTests(unittest.TestCase):
    def test_scanner_formats_and_fraction_validation(self):
        self.check_scanner_formats()

    @unittest.skipUnless(shutil.which("node"), "node is required for client-side format test")
    def check_scanner_formats(self):
        check_scanner_formats()


def check_scanner_formats():
    node = shutil.which("node")
    html = (Path(__file__).resolve().parents[1] / "openparlay" / "tools.html").read_text(encoding="utf-8")
    script = re.search(r"<script>(.*?)</script>", html, re.S).group(1)
    harness = r'''
const assert = require('node:assert/strict');
const elements = {};
function element() {
  return {value: '', textContent: '', children: [], dataset: {}, classList: {toggle() {}},
    append(...items) { this.children.push(...items); }, replaceChildren() { this.children = []; },
    insertRow() { const row = element(); this.children.push(row); return row; },
    setAttribute() {}, removeAttribute() {}, addEventListener() {}, toggleAttribute() {}};
}
global.document = {getElementById(id) { return elements[id] ||= element(); },
  createElement: element, createTextNode: text => ({textContent: text}), querySelectorAll: () => []};
global.fetch = async () => ({json: async () => ({})});
elements.fmt = element(); elements.fmt.value = 'american';
'''
    checks = r'''
const row = {game:'A', market:'h2h', outcome:'A', best:{book:'X', price:2.5}, prices:[{book:'X',price:2.5}]};
const data = {screen:[row], arbs:[{game:'A',market:'h2h',margin_pct:1,profit:2,oldest_age_seconds:3,legs:[{outcome:'A',book:'X',price:2.5,stake:10}]}], ev:[{game:'A',market:'h2h',outcome:'A',book:'X',price:2.5,fair_prob:0.4,ev_pct:5}]};
data.arbs[0].legs = [{outcome:'H',point:-3.5,book:'X',price:2.5,stake:10}, {outcome:'A',point:3.5,book:'Y',price:2.5,stake:10}];
scanResults = data; renderScan(data);
const cells = id => elements[id].children.map(row => row.children.map(cell => cell.textContent));
assert.equal(cells('screenT')[1][4], '+150');
assert.match(cells('arbT')[1][5], /\+150/);
assert.match(cells('arbT')[1][5], /H -3\.5 X/);
assert.match(cells('arbT')[1][5], /A \+3\.5 Y/);
assert.equal(cells('evT')[1][4], '+150');
elements.fmt.value = 'fractional'; elements.fmt.onchange();
assert.equal(cells('screenT')[1][4], '3/2');
assert.match(cells('screenT')[0][4], /Fractional/);
assert.match(cells('arbT')[1][5], /3\/2/);
assert.equal(cells('evT')[1][4], '3/2');
elements.fmt.value = 'decimal'; elements.fmt.onchange();
assert.equal(cells('evT')[1][4], '2.5');
for (const input of ['5', '5/2/3', '1/-2', '1e2/3', '1/0', '0/2', '.5/2']) assert.equal(toDec(input, 'fractional'), null, input);
for (const [input, expected] of [['5 / 2', 3.5], ['0.5/2', 1.25], ['EVS', 2]]) assert.equal(toDec(input, 'fractional'), expected);
curFmt = 'fractional'; elements.fmt.value = 'american';
const input = {value:'5/2/3'}; oddsInputs.push({i:input, t:{}, label:'American'});
elements.fmt.onchange();
assert.equal(input.value, '5/2/3'); assert.equal(curFmt, 'fractional'); assert.equal(elements.fmt.value, 'fractional');
'''
    result = subprocess.run([node, "-"], input=harness + script + checks, text=True, capture_output=True)
    if result.returncode != 0:
        raise AssertionError(result.stderr)
