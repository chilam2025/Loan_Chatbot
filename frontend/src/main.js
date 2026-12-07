import en from "./locales/en.js";
import hi from "./locales/hi.js";
import {
  answerQuestion,
  askAssistant,
  checkReadiness,
  confirmOtp,
  getNextQuestion,
  recordIncomeDocument,
  requestOtp,
  startApplication,
  submitApplication,
  verifyPan,
} from "./services/applicationApi.js";
import { ApiError } from "./services/applicationApi.js";

// Steps: welcome → consent → question (repeated, driven by the backend) → mobile → otp
// → pan → document → review → decided. The backend decides every outcome.
const CURRENCY_QUESTIONS = new Set(["net_salary", "vehicle_price", "loan_amount"]);
const SAFE_EXPLANATION_FACTORS = new Map([
  ["Loan size relative to vehicle price", "factorLoanVehicle"],
  ["Loan amount", "factorLoanAmount"],
  ["Age", "factorAge"],
  ["Active-loan status", "factorActiveLoan"],
  ["Vehicle", "factorVehicle"],
]);
const EXPLANATION_STRENGTHS = new Map([
  ["slight", "factorStrengthSlight"],
  ["moderate", "factorStrengthModerate"],
  ["strong", "factorStrengthStrong"],
]);
const dictionaries = { en, hi };
const state = {
  language: readLanguage(),
  step: "welcome",
  applicationId: null,
  question: null,
  progress: { answered: 0, total: 0 },
  answers: [],
  challenge: null,
  mobileNumber: null,
  decision: null,
  busy: false,
  editingAnswer: false,
  // From /ready: "mock" means OTP and PAN checks are simulated for the demo.
  verificationProvider: null,
};
const $ = (selector) => document.querySelector(selector);
const messages = $("#messages");
const form = $("#response-form");
const assistantForm = $("#assistant-form");

function readLanguage() {
  try { return localStorage.getItem("loan-chat-language") || "en"; } catch { return "en"; }
}
function t(key) { return dictionaries[state.language][key] ?? dictionaries.en[key] ?? key; }
function currency(value) {
  return new Intl.NumberFormat(dictionaries[state.language].locale, {
    style: "currency", currency: "INR", maximumFractionDigits: 0,
  }).format(Number(value));
}

function progressPercent() {
  const { answered, total } = state.progress;
  const questionShare = total ? Math.round((answered / total) * 70) : 0;
  return ({
    welcome: 0, consent: 5, consentDeclined: 0, question: 5 + questionShare,
    mobile: 78, otp: 82, pan: 86, document: 90, review: 95, decided: 100,
  })[state.step] ?? 0;
}

function updateChrome() {
  document.documentElement.lang = state.language === "hi" ? "hi" : "en";
  $("#eyebrow").textContent = t("eyebrow"); $("#page-title").textContent = t("title"); $("#intro-copy").textContent = t("intro");
  $("#privacy-note").textContent = t("privacy"); $("#prototype-note").textContent = t("prototype");
  const percent = progressPercent();
  $("#progress-count").textContent = `${percent}%`;
  $(".progress-track").setAttribute("aria-valuenow", String(percent));
  $(".progress-value").style.width = `${percent}%`;
  $("#progress-label").textContent = t(state.step === "welcome" ? "start" : "progress");
  $("#language").value = state.language;
  $("#language").disabled = Boolean(state.applicationId);
  $("#language").title = state.applicationId ? t("languageLocked") : "";
  $("#assistant-launcher-label").textContent = t("assistantOpen");
  $("#assistant-close").setAttribute("aria-label", t("assistantClose"));
  $("#assistant-kicker").textContent = t("assistantKicker");
  $("#assistant-title").textContent = t("assistantTitle");
  $("#assistant-description").textContent = t("assistantDescription");
  $("#assistant-welcome").textContent = t("assistantWelcome");
  $("#assistant-message").placeholder = t("assistantPlaceholder");
  $("#assistant-privacy").textContent = t("assistantPrivacy");
  $("#assistant-form button").textContent = t("assistantAsk");
}

function bot(text) {
  const item = document.createElement("article"); item.className = "message bot-message";
  const avatar = document.createElement("span"); avatar.className = "avatar"; avatar.setAttribute("aria-hidden", "true"); avatar.textContent = "A";
  const bubble = document.createElement("p"); bubble.className = "bubble"; bubble.textContent = text;
  item.append(avatar, bubble); messages.append(item); item.scrollIntoView({ block: "nearest" });
}
function applicant(text) {
  const item = document.createElement("p"); item.className = "message applicant-message bubble"; item.textContent = text;
  messages.append(item); item.scrollIntoView({ block: "nearest" });
}
function assistantBubble(text, role = "ai") {
  const bubble = document.createElement("p");
  bubble.className = `assistant-bubble assistant-${role}`;
  bubble.textContent = text;
  $("#assistant-response").append(bubble);
  bubble.scrollIntoView({ block: "nearest" });
  return bubble;
}
function maskMobile(number) { return `••••••${number.slice(-4)}`; }
function button(label, action, className = "primary-button") {
  const control = document.createElement("button"); control.type = "button"; control.className = className;
  control.textContent = label; control.disabled = state.busy; control.addEventListener("click", action); return control;
}
function submitButton(label) {
  const control = document.createElement("button"); control.type = "submit"; control.className = "primary-button";
  control.textContent = state.busy ? t("working") : label; control.disabled = state.busy; return control;
}
function field(labelText, helpText, input, prefix) {
  const label = document.createElement("label"); label.className = "field-label"; label.htmlFor = "answer"; label.textContent = labelText;
  const help = document.createElement("span"); help.className = "field-help"; help.id = "answer-help"; help.textContent = helpText || "";
  const error = document.createElement("span"); error.id = "answer-error"; error.className = "field-error"; error.setAttribute("role", "alert");
  input.id = "answer"; input.required = true; input.setAttribute("aria-describedby", "answer-help answer-error");
  form.append(label);
  if (prefix) { const span = document.createElement("span"); span.className = "currency-prefix"; span.textContent = prefix; form.append(span); input.classList.add("currency-input"); }
  form.append(input, help, error);
}
function showError(message) { const error = $("#answer-error"); if (error) error.textContent = message; else bot(message); }
// Backend error details are English, so other languages get a localized message by status.
const STATUS_MESSAGES = new Map([[404, "notFound"], [409, "stateConflict"], [503, "serviceUnavailable"]]);
function errorMessage(error) {
  if (error?.status === 0) return t("backendOffline");
  if (state.language === "en" && typeof error?.detail === "string") return error.detail;
  return t(STATUS_MESSAGES.get(error?.status) ?? "validationSummary");
}

function panVerificationIsMock() {
  const provider = state.verificationProvider ?? "";
  return provider === "mock" || provider.includes("pan:mock");
}

function renderQuestionInput(question) {
  let input;
  if (question.answer_type === "choice") {
    input = document.createElement("select");
    const placeholder = document.createElement("option"); placeholder.value = ""; placeholder.textContent = t("choose"); input.append(placeholder);
    for (const choice of question.choices) { const option = document.createElement("option"); option.value = choice.value; option.textContent = choice.label; input.append(option); }
  } else {
    input = document.createElement("input"); input.autocomplete = "off";
    if (question.answer_type === "integer") {
      input.type = "number"; input.step = "1"; input.inputMode = "numeric";
      if (question.minimum !== null) input.min = String(question.minimum);
      if (question.maximum !== null) input.max = String(question.maximum);
    } else {
      input.type = "text";
      if (question.pattern) input.pattern = question.pattern.replace(/^\^|\$$/g, "");
      if (question.question_id === "pincode") { input.inputMode = "numeric"; input.maxLength = 6; }
    }
  }
  if (state.draftAnswer !== undefined) input.value = state.draftAnswer;
  const prefix = CURRENCY_QUESTIONS.has(question.question_id) ? t("currencyPrefix") : null;
  field(question.prompt, t(`${question.question_id}Help`) === `${question.question_id}Help` ? "" : t(`${question.question_id}Help`), input, prefix);
}

function renderForm() {
  form.replaceChildren(); form.hidden = false;
  switch (state.step) {
    case "welcome":
      form.append(button(t("startButton"), () => { state.step = "consent"; bot(t("consent")); refresh(); }));
      return;
    case "consent":
      form.append(
        button(t("no"), () => { state.step = "consentDeclined"; bot(t("consentDeclined")); refresh(); }, "secondary-button"),
        button(t("yes"), begin),
      );
      return;
    case "consentDeclined":
      form.append(button(t("startAgain"), restart));
      return;
    case "decided":
      renderDecision();
      return;
    case "question":
      renderQuestionInput(state.question); break;
    case "mobile": {
      const input = document.createElement("input"); input.type = "tel"; input.inputMode = "numeric"; input.maxLength = 16; input.autocomplete = "tel-national";
      field(t("mobile"), t("mobileHelp"), input); break;
    }
    case "otp": {
      const input = document.createElement("input"); input.type = "text"; input.inputMode = "numeric"; input.maxLength = 6; input.autocomplete = "one-time-code";
      const help = state.challenge.mock_code
        ? `${t("otpTestHelp")} ${state.challenge.mock_code}`
        : t("otpHelp");
      field(state.challenge.delivery === "mock" ? t("otpMock") : t("otp"), help, input); break;
    }
    case "pan": {
      const name = document.createElement("input"); name.type = "text"; name.id = "full-name"; name.name = "full-name"; name.maxLength = 85; name.autocomplete = "name"; name.required = true;
      const nameLabel = document.createElement("label"); nameLabel.className = "field-label"; nameLabel.htmlFor = "full-name"; nameLabel.textContent = t("legalName");
      const dob = document.createElement("input"); dob.type = "date"; dob.id = "date-of-birth"; dob.name = "date-of-birth"; dob.autocomplete = "bday"; dob.required = true;
      const dobLabel = document.createElement("label"); dobLabel.className = "field-label"; dobLabel.htmlFor = "date-of-birth"; dobLabel.textContent = t("dateOfBirth");
      const input = document.createElement("input"); input.type = "password"; input.maxLength = 10; input.autocomplete = "off"; input.style.textTransform = "uppercase";
      field(t("pan"), panVerificationIsMock() ? t("panHelpMock") : t("panHelp"), input);
      form.insertBefore(nameLabel, form.firstChild); form.insertBefore(name, form.children[1]);
      form.insertBefore(dobLabel, form.children[2]); form.insertBefore(dob, form.children[3]);
      break;
    }
    case "document": {
      const input = document.createElement("input"); input.type = "file"; input.accept = "application/pdf,image/jpeg,image/png";
      field(t("document"), t("documentHelp"), input); break;
    }
    case "review":
      renderReview(); return;
    default:
      return;
  }
  if (
    (state.step === "question" || state.step === "mobile")
    && state.answers.length
    && !state.editingAnswer
  ) {
    form.append(button(t("back"), editPreviousAnswer, "text-button"));
  }
  form.append(submitButton(t("continue")));
  $("#answer")?.focus();
}

function renderReview() {
  const heading = document.createElement("h2"); heading.className = "review-heading"; heading.textContent = t("reviewTitle");
  const notice = document.createElement("p"); notice.className = "review-notice"; notice.textContent = t("reviewLocked");
  const list = document.createElement("dl"); list.className = "review-list";
  for (const { prompt, display } of state.answers) {
    const term = document.createElement("dt"); term.textContent = prompt;
    const detail = document.createElement("dd"); detail.textContent = display; list.append(term, detail);
  }
  form.append(heading, notice, list, button(state.busy ? t("working") : t("submit"), submit));
}

function renderDecision() {
  const result = state.decision;
  const heading = document.createElement("h2");
  heading.className = "review-heading";
  heading.textContent = t("resultTitle");
  const outcome = document.createElement("p");
  outcome.className = "review-notice decision-result";
  if (result?.decision) outcome.classList.add(`decision-${result.decision.toLowerCase()}`);
  outcome.textContent = t({
    APPROVED: "approved",
    DECLINED: "declinedDecision",
    MANUAL_REVIEW: "manualReview",
  }[result?.decision] ?? "decisionUnknown");
  const caveat = document.createElement("p");
  caveat.className = "review-notice";
  caveat.textContent = t("prototypeDecisionNote");
  form.append(heading, outcome, caveat);

  const explanation = result?.explanation;
  const groups = [
    [explanation?.factors_raising_decline_score ?? [], "factorsRaising"],
    [explanation?.factors_lowering_decline_score ?? [], "factorsLowering"],
  ].map(([items, label]) => [
    items.filter((item) => SAFE_EXPLANATION_FACTORS.has(item.factor) && EXPLANATION_STRENGTHS.has(item.strength)),
    label,
  ]).filter(([items]) => items.length);

  if (groups.length) {
    const factorsHeading = document.createElement("h3");
    factorsHeading.className = "review-heading explanation-heading";
    factorsHeading.textContent = t("explanationTitle");
    form.append(factorsHeading);
    for (const [items, label] of groups) {
      const group = document.createElement("section");
      group.className = "factor-group";
      const groupHeading = document.createElement("h4");
      groupHeading.textContent = t(label);
      const list = document.createElement("ul");
      for (const item of items) {
        const row = document.createElement("li");
        row.textContent = `${t(SAFE_EXPLANATION_FACTORS.get(item.factor))}: ${t(EXPLANATION_STRENGTHS.get(item.strength))}`;
        list.append(row);
      }
      group.append(groupHeading, list);
      form.append(group);
    }
  }
  const nextActionKey = {
    review_sanction_documents: "nextApproved",
    view_decision: "nextDeclined",
  }[result?.next_action];
  if (nextActionKey) {
    const nextStep = document.createElement("p");
    nextStep.className = "review-notice next-step";
    nextStep.textContent = t(nextActionKey);
    form.append(nextStep);
  }
  form.append(button(t("startAgain"), restart, "secondary-button"));
}

function refresh() { updateChrome(); renderForm(); }

async function withBusy(action) {
  if (state.busy) return;
  state.busy = true; renderForm();
  try { await action(); }
  catch (error) { state.busy = false; renderForm(); showError(errorMessage(error)); return; }
  state.busy = false; refresh();
}

function begin() {
  return withBusy(async () => {
    applicant(t("yes"));
    // Do not collect any answers unless the credit model can actually decide.
    const readiness = await checkReadiness();
    state.verificationProvider = readiness.verification_provider ?? null;
    if (readiness.status !== "ready" || !readiness.model_loaded || !readiness.reference_tables_loaded) {
      throw new ApiError(503, null);
    }
    const created = await startApplication(dictionaries[state.language].locale);
    state.applicationId = created.application_id;
    showQuestionnaire(await getNextQuestion(state.applicationId));
  });
}

function showQuestionnaire(progress) {
  state.progress = { answered: progress.answered_questions, total: progress.total_questions };
  if (progress.question) {
    state.step = "question"; state.question = progress.question; bot(progress.question.prompt);
  } else {
    state.step = "mobile"; state.question = null; bot(t("verificationIntro")); bot(t("mobile"));
  }
}

function displayAnswer(question, raw) {
  if (question.answer_type === "choice") return question.choices.find((choice) => choice.value === raw)?.label ?? raw;
  if (CURRENCY_QUESTIONS.has(question.question_id)) return currency(raw);
  return raw;
}

function editPreviousAnswer() {
  const previous = state.answers.pop();
  if (!previous) return;
  state.editingAnswer = true;
  state.step = "question";
  state.question = previous.question;
  state.draftAnswer = previous.raw;
  state.progress = {
    ...state.progress,
    answered: Math.max(0, state.progress.answered - 1),
  };
  bot(t("editPrevious"));
  bot(previous.question.prompt);
  refresh();
}

async function handleAnswer(raw) {
  const question = state.question;
  const value = question.answer_type === "integer" ? Number(raw) : raw;
  if (question.answer_type === "integer" && !Number.isInteger(value)) throw new Error(t("wholeNumber"));
  const progress = await answerQuestion(state.applicationId, question.question_id, value);
  state.draftAnswer = undefined;
  state.editingAnswer = false;
  const display = String(displayAnswer(question, raw));
  applicant(display);
  state.answers.push({ question, raw, prompt: question.prompt, display });
  showQuestionnaire(progress);
}

async function handleVerification(input, identity = null) {
  if (state.step === "mobile") {
    // Accept common ways of writing an Indian number: spaces, dashes, +91, or a leading 0.
    const mobile = input.value.replace(/[\s-]/g, "").replace(/^(\+?91|0)(?=\d{10}$)/, "");
    if (!/^[6-9]\d{9}$/.test(mobile)) throw new Error(t("mobileError"));
    state.challenge = await requestOtp(state.applicationId, mobile);
    state.mobileNumber = mobile;
    applicant(maskMobile(mobile)); state.step = "otp";
    bot(state.challenge.delivery === "mock" ? t("otpMock") : t("otp"));
  } else if (state.step === "otp") {
    const result = await confirmOtp(
      state.applicationId,
      state.challenge.challenge_id,
      state.mobileNumber,
      input.value.trim(),
    );
    applicant("••••••");
    if (result.status === "MANUAL_REVIEW") {
      state.decision = { decision: "MANUAL_REVIEW" };
      state.step = "decided";
      bot(t("manualReview"));
      return;
    }
    state.step = "pan"; bot(t("pan"));
  } else if (state.step === "pan") {
    const pan = input.value.trim().toUpperCase();
    const fullName = identity?.fullName;
    const dateOfBirth = identity?.dateOfBirth;
    if (!/^[A-Z]{5}\d{4}[A-Z]$/.test(pan)) throw new Error(t("panError"));
    if (!fullName || !dateOfBirth) throw new Error(t("identityError"));
    await verifyPan(state.applicationId, pan, fullName, dateOfBirth);
    applicant(t("panMasked")); state.step = "document"; bot(t("document"));
  } else if (state.step === "document") {
    const file = input.files?.[0];
    if (!file) throw new Error(t("documentRequired"));
    await recordIncomeDocument(state.applicationId, file);
    applicant(file.name); state.step = "review"; bot(t("review"));
  }
}

function submit() {
  return withBusy(async () => {
    const decision = await submitApplication(state.applicationId);
    state.decision = decision; state.step = "decided";
    bot(t("resultTitle"));
  });
}

function restart() {
  messages.replaceChildren();
  Object.assign(state, { step: "welcome", applicationId: null, question: null, progress: { answered: 0, total: 0 }, answers: [], challenge: null, mobileNumber: null, decision: null, draftAnswer: undefined, editingAnswer: false });
  bot(t("welcome")); refresh();
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  const input = $("#answer");
  if (!input) return;
  const raw = input.type === "file" ? "file" : input.value.trim();
  if (!raw || !input.checkValidity()) { showError(t("validationSummary")); input.focus(); return; }
  if (state.step === "question") state.draftAnswer = raw;
  const identity = state.step === "pan" ? {
    fullName: $("#full-name")?.value.trim(),
    dateOfBirth: $("#date-of-birth")?.value,
  } : null;
  withBusy(async () => {
    try {
      if (state.step === "question") await handleAnswer(raw);
      else await handleVerification(input, identity);
    } catch (error) {
      if (error instanceof Error && !("status" in error)) { const wrapped = new Error(error.message); wrapped.detail = error.message; throw wrapped; }
      throw error;
    }
  });
});

assistantForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const input = $("#assistant-message");
  const button = $("#assistant-form button");
  const message = input.value.trim();
  if (!message) return;
  button.disabled = true;
  assistantBubble(message, "user");
  const pending = assistantBubble(t("assistantWorking"));
  input.value = "";
  try {
    const result = await askAssistant(message, dictionaries[state.language].locale);
    pending.textContent = result.reply;
  } catch (error) {
    pending.textContent = errorMessage(error);
  } finally {
    button.disabled = false;
    input.focus();
  }
});

// LoanBee opens as a conversation panel from the floating button.
const assistantPanel = $("#assistant-panel");
const assistantLauncher = $("#assistant-launcher");
function setAssistantOpen(open) {
  assistantPanel.hidden = !open;
  assistantLauncher.setAttribute("aria-expanded", String(open));
  if (open) $("#assistant-message").focus();
  else assistantLauncher.focus();
}
assistantLauncher.addEventListener("click", () => setAssistantOpen(true));
$("#assistant-close").addEventListener("click", () => setAssistantOpen(false));
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && !assistantPanel.hidden) setAssistantOpen(false);
});

$("#language").addEventListener("change", (event) => {
  state.language = event.target.value;
  try { localStorage.setItem("loan-chat-language", state.language); } catch { /* storage unavailable */ }
  refresh();
});

updateChrome(); bot(t("welcome")); renderForm();
