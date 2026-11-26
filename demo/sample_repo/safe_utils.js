function greet(name) {
  return `Hello ${name}`;
}

function sum(values) {
  return values.reduce((total, value) => total + value, 0);
}

module.exports = { greet, sum };
