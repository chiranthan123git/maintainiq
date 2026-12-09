import test from "node:test";
import assert from "node:assert/strict";
import {
  validatePredictionForm,
  buildInitialDynamicForm,
  validateDynamicPredictionForm,
  formatNumericHint,
  formatMetricPercentage,
} from "./validation.js";

const VALID_FORM = {
  product_type: "M",
  air_temp: "298.1",
  process_temp: "308.6",
  rotational_speed: "1500",
  torque: "40",
  tool_wear: "100",
};

test("accepts valid numeric string and number inputs", () => {
  const res = validatePredictionForm(VALID_FORM);
  assert.equal(res.error, undefined);
  assert.deepEqual(res.payload, {
    product_type: "M",
    air_temp: 298.1,
    process_temp: 308.6,
    rotational_speed: 1500,
    torque: 40,
    tool_wear: 100,
  });
});

test("rejects empty or whitespace numeric inputs instead of coercing to zero", () => {
  for (const emptyValue of ["", "   ", null, undefined]) {
    const res = validatePredictionForm({ ...VALID_FORM, air_temp: emptyValue });
    assert.equal(res.payload, undefined);
    assert.match(res.error, /Air Temperature \(K\)/);
  }
});

test("rejects NaN, Infinity, negative, boolean, and non-numeric values", () => {
  for (const badValue of ["NaN", "Infinity", "-Infinity", "-5", "abc", true, false, NaN, Infinity]) {
    const res = validatePredictionForm({ ...VALID_FORM, torque: badValue });
    assert.equal(res.payload, undefined);
    assert.match(res.error, /Torque \(Nm\)/);
  }
});

test("rejects invalid product type", () => {
  const res = validatePredictionForm({ ...VALID_FORM, product_type: "X" });
  assert.equal(res.payload, undefined);
  assert.match(res.error, /Product Type/);
});

test("builds dynamic form defaults from observed training medians and categories", () => {
  const schema = [
    { name: "temp_delta", kind: "numeric", min: -12.5, max: 18.0, median: -4.015000000000001, categories: null },
    { name: "shift", kind: "categorical", min: null, max: null, median: null, categories: ["Day", "Night"] },
  ];
  const initial = buildInitialDynamicForm(schema);
  assert.deepEqual(initial, { temp_delta: "-4.015", shift: "Day" });
  assert.equal(formatNumericHint(schema[0]), "Observed: -12.5 to 18 · Median: -4.015");
  assert.equal(formatMetricPercentage(0.875), "87.50%");
  assert.equal(formatMetricPercentage(null), "N/A");
});

test("dynamic custom form allows finite negative numbers and rejects invalid values", () => {
  const schema = [
    { name: "temp_delta", kind: "numeric", min: -15, max: 15, median: 0, categories: null },
    { name: "shift", kind: "categorical", min: null, max: null, median: null, categories: ["Day", "Night"] },
  ];

  const validNeg = validateDynamicPredictionForm({ temp_delta: "-8.25", shift: "Night" }, schema);
  assert.equal(validNeg.error, undefined);
  assert.deepEqual(validNeg.payload, { inputs: { temp_delta: -8.25, shift: "Night" }, threshold: 0.5 });

  for (const badVal of ["", "  ", "NaN", "Infinity", "-Infinity", "bad", true, false, null]) {
    const invalid = validateDynamicPredictionForm({ temp_delta: badVal, shift: "Day" }, schema);
    assert.equal(invalid.payload, undefined);
    assert.match(invalid.error, /temp_delta/);
  }
});
