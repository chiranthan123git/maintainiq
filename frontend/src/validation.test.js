import test from "node:test";
import assert from "node:assert/strict";
import { validatePredictionForm } from "./validation.js";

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
