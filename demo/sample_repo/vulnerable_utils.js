const { exec } = require("child_process");

function render(userHtml) {
  document.body.innerHTML = userHtml;
}

function runCommand(command) {
  return exec(command, { shell: true });
}

module.exports = { render, runCommand };
