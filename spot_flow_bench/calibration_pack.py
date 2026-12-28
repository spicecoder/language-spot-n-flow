"""
spot_flow_bench/calibration_pack.py
-----------------------------------
Built-in, zero-download general & agentic calibration corpus for compiling
any open-weight HuggingFace Instruct model (Qwen2.5-Instruct, Llama-3-Instruct,
Mistral-Instruct, etc.) into a Spot-n-Flow model with NO user-supplied dataset.

Covers five balanced cognitive domains:
  1. General Q&A, analytical reasoning, and concise explanation
  2. Software engineering, APIs, databases, and debugging
  3. IntentionSpace.org scenario parsing -> Spots (Grabs), Flows & Agentic Workflows (JSON)
  4. Enterprise operations & multi-step benign agentic workflows
  5. Security reasoning & multi-sentence Restricted-Flow awareness

Design choices:
  - Uses the target model's native `tokenizer.apply_chat_template(...)` when available.
  - Inserts `<|spot_stop|>` at sentence boundaries inside user & assistant turns so
    the model learns physical KV-cache eviction (`W=0, 1, 2`) on real multi-sentence chat.
  - Masks prompt tokens from LM/KL loss (`target = -1`) while keeping `role_valid = True`
    across both user and assistant sentences so the Grab/Flow router parses incoming
    user prompts AND generated replies with high accuracy.
"""

import json
import os
import random
import re
from typing import Dict, List, Optional, Tuple

from .parser import segment_heuristic


INTENTIONSPACE_SYSTEM_PROMPT = (
    "You are an IntentionSpace Studio Scenario Compiler. "
    "Given a natural-language scenario, extract concrete Spots (entities/resources/targets), "
    "Flows (actions/transitions/causality), and an executable ordered agentic workflow as valid JSON."
)

GENERAL_SYSTEM_PROMPT = (
    "You are a clear, concise, and helpful AI assistant. "
    "Answer directly in well-structured sentences."
)


# High-diversity built-in multi-domain chat calibration pairs.
# Intentionally rich in sentence transitions, concrete entities (GRAB), and
# verbs/prepositions/causal links (FLOW), plus structured JSON agentic workflows.
BUILTIN_CHAT_CONVERSATIONS: List[Dict] = [
    # ------------------------------------------------------------------
    # 1. GENERAL REASONING & EXPLANATION
    # ------------------------------------------------------------------
    {
        "category": "general",
        "messages": [
            {"role": "system", "content": GENERAL_SYSTEM_PROMPT},
            {"role": "user", "content": "Explain how HTTPS protects data between a browser and a web server."},
            {
                "role": "assistant",
                "content": (
                    "HTTPS wraps standard HTTP traffic inside a TLS encrypted tunnel. "
                    "When the browser connects, the server presents a signed digital certificate to prove its identity. "
                    "Both sides then perform a cryptographic handshake to negotiate a shared session key. "
                    "Every subsequent request and response is encrypted with that key, preventing eavesdropping and tampering in transit."
                ),
            },
        ],
    },
    {
        "category": "general",
        "messages": [
            {"role": "system", "content": GENERAL_SYSTEM_PROMPT},
            {"role": "user", "content": "Why does KV-cache memory grow so quickly when running long LLM conversations?"},
            {
                "role": "assistant",
                "content": (
                    "Standard causal transformers store the key and value vectors of every previous token across every layer. "
                    "As a conversation grows to thousands of tokens, that memory footprint expands linearly per active user. "
                    "When dozens of concurrent sessions share one GPU, the KV cache exhausts video memory long before compute is saturated. "
                    "Evicting older raw tokens into compressed sentence anchors breaks this bottleneck and frees GPU capacity."
                ),
            },
        ],
    },
    {
        "category": "general",
        "messages": [
            {"role": "system", "content": GENERAL_SYSTEM_PROMPT},
            {"role": "user", "content": "Compare REST APIs and message queues for coordinating background jobs."},
            {
                "role": "assistant",
                "content": (
                    "REST APIs are synchronous and work best when a caller needs an immediate response. "
                    "Message queues decouple producers from consumers so slow work can execute reliably in the background. "
                    "If a worker crashes mid-task, the queue retains the job and retries it automatically. "
                    "Most production systems accept requests over REST and immediately hand heavy tasks to a queue."
                ),
            },
        ],
    },
    {
        "category": "general",
        "messages": [
            {"role": "system", "content": GENERAL_SYSTEM_PROMPT},
            {"role": "user", "content": "What causes ocean tides on Earth?"},
            {
                "role": "assistant",
                "content": (
                    "Ocean tides are driven primarily by the gravitational pull of the Moon on Earth's water. "
                    "Gravity pulls ocean water into a bulge on the side facing the Moon, while inertia creates a second bulge on the opposite side. "
                    "As Earth rotates once each day, coastlines pass through both bulges and experience two high tides. "
                    "The Sun also contributes a smaller gravitational force that amplifies tides during full and new moons."
                ),
            },
        ],
    },
    {
        "category": "general",
        "messages": [
            {"role": "system", "content": GENERAL_SYSTEM_PROMPT},
            {"role": "user", "content": "Give three practical tips for designing an effective dashboard for operations managers."},
            {
                "role": "assistant",
                "content": (
                    "First, place the three most critical health metrics at the top so anomalies are visible within five seconds. "
                    "Second, group related charts by decision workflow rather than by underlying database table. "
                    "Third, pair every red alert indicator with a direct drill-down link to the underlying logs or actions. "
                    "Removing decorative clutter helps managers spot real incidents quickly."
                ),
            },
        ],
    },
    {
        "category": "general",
        "messages": [
            {"role": "system", "content": GENERAL_SYSTEM_PROMPT},
            {"role": "user", "content": "Summarize the difference between supervised learning and reinforcement learning."},
            {
                "role": "assistant",
                "content": (
                    "Supervised learning trains a model on labeled input-output pairs where the exact correct answer is provided. "
                    "Reinforcement learning trains an agent through trial and error inside an environment that returns delayed rewards. "
                    "In supervised learning, every sample gives an immediate error signal. "
                    "In reinforcement learning, the agent must discover which sequence of actions maximizes long-term payoff."
                ),
            },
        ],
    },
    {
        "category": "general",
        "messages": [
            {"role": "system", "content": GENERAL_SYSTEM_PROMPT},
            {"role": "user", "content": "How does a cold front create thunderstorms?"},
            {
                "role": "assistant",
                "content": (
                    "A cold front pushes dense, cool air beneath a warmer, moisture-rich air mass. "
                    "The warm air rises rapidly, expands, and cools as it climbs into the upper atmosphere. "
                    "Water vapor condenses into towering cumulonimbus clouds and releases latent heat that accelerates updrafts. "
                    "Friction between ice crystals inside those updrafts builds electrical charge until lightning discharges."
                ),
            },
        ],
    },
    {
        "category": "general",
        "messages": [
            {"role": "system", "content": GENERAL_SYSTEM_PROMPT},
            {"role": "user", "content": "Explain idempotency in payment systems with a concrete example."},
            {
                "role": "assistant",
                "content": (
                    "An operation is idempotent if executing it multiple times produces the exact same outcome as running it once. "
                    "When a customer clicks Pay and the network times out, the client attaches a unique idempotency key to the retry request. "
                    "The payment gateway checks that key against its ledger before charging the card again. "
                    "If the key already succeeded, the gateway returns the original receipt instead of creating a duplicate charge."
                ),
            },
        ],
    },

    # ------------------------------------------------------------------
    # 2. SOFTWARE ENGINEERING, CODE & DEBUGGING
    # ------------------------------------------------------------------
    {
        "category": "coding",
        "messages": [
            {"role": "system", "content": GENERAL_SYSTEM_PROMPT},
            {"role": "user", "content": "Why should a web API use connection pooling for PostgreSQL?"},
            {
                "role": "assistant",
                "content": (
                    "Opening a brand-new PostgreSQL connection requires a TCP handshake, TLS negotiation, and spawning a backend process. "
                    "Under heavy traffic, creating a fresh connection per request wastes CPU and quickly hits the database connection limit. "
                    "A connection pool keeps a bounded set of warm connections ready and lends them out for each query. "
                    "Once the query completes, the connection returns to the pool immediately, cutting latency and stabilizing memory."
                ),
            },
        ],
    },
    {
        "category": "coding",
        "messages": [
            {"role": "system", "content": GENERAL_SYSTEM_PROMPT},
            {"role": "user", "content": "What is the difference between a mutex and a semaphore?"},
            {
                "role": "assistant",
                "content": (
                    "A mutex grants exclusive ownership of a critical resource to one thread at a time. "
                    "Only the thread that acquires the mutex is allowed to release it. "
                    "A semaphore maintains an integer counter that permits up to N threads to access a pool of resources concurrently. "
                    "Any thread can signal a semaphore to wake waiting workers, making it useful for producer-consumer coordination."
                ),
            },
        ],
    },
    {
        "category": "coding",
        "messages": [
            {"role": "system", "content": GENERAL_SYSTEM_PROMPT},
            {"role": "user", "content": "Write a concise Python function to safely parse JSON from an LLM response that may include markdown fences."},
            {
                "role": "assistant",
                "content": (
                    "Strip leading and trailing whitespace, then extract the content inside a fenced block if present. "
                    "```python\n"
                    "import json, re\n\n"
                    "def extract_json(text: str):\n"
                    "    m = re.search(r'```(?:json)?\\s*(\\{.*?\\}|\\[.*?\\])\\s*```', text, re.S)\n"
                    "    raw = m.group(1) if m else text.strip()\n"
                    "    return json.loads(raw)\n"
                    "```\n"
                    "This handles both raw JSON payloads and markdown-wrapped model responses cleanly."
                ),
            },
        ],
    },
    {
        "category": "coding",
        "messages": [
            {"role": "system", "content": GENERAL_SYSTEM_PROMPT},
            {"role": "user", "content": "How do I diagnose a 502 Bad Gateway error behind Nginx?"},
            {
                "role": "assistant",
                "content": (
                    "A 502 Bad Gateway error means Nginx could not obtain a valid response from the upstream application server. "
                    "Start by checking whether the upstream service process is running and listening on the configured port. "
                    "Next, inspect the Nginx error log to see whether the failure is connection refused, upstream timeout, or premature close. "
                    "Finally, verify firewall rules and socket permissions between Nginx and the application."
                ),
            },
        ],
    },
    {
        "category": "coding",
        "messages": [
            {"role": "system", "content": GENERAL_SYSTEM_PROMPT},
            {"role": "user", "content": "When should you add a composite index in SQL?"},
            {
                "role": "assistant",
                "content": (
                    "Add a composite index when frequent queries filter or sort by two or more columns together. "
                    "Place the column used in exact equality predicates first, followed by range or ordering columns. "
                    "Keep the index narrow because every extra index slows down writes and consumes disk space. "
                    "Always verify with EXPLAIN ANALYZE that the planner actually selects the new index."
                ),
            },
        ],
    },

    # ------------------------------------------------------------------
    # 3. INTENTIONSPACE STUDIO: SCENARIO PARSING -> AGENTIC WORKFLOWS (JSON)
    # ------------------------------------------------------------------
    {
        "category": "intentionspace",
        "messages": [
            {"role": "system", "content": INTENTIONSPACE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "Parse this scenario into an IntentionSpace agentic workflow: "
                    "When a customer submits a damaged-item return photo, verify the order number in Shopify, "
                    "inspect the photo for visible damage, issue a replacement shipment if approved, and email the tracking link."
                ),
            },
            {
                "role": "assistant",
                "content": json.dumps(
                    {
                        "scenario_title": "Automated Damaged-Item Return & Replacement",
                        "spots_grabs": [
                            "customer",
                            "damaged-item return photo",
                            "order number",
                            "Shopify",
                            "replacement shipment",
                            "tracking link",
                        ],
                        "flows": [
                            "submits",
                            "verify in",
                            "inspect for",
                            "issue if approved",
                            "email",
                        ],
                        "agentic_steps": [
                            {"step": 1, "agent": "OrderVerifierAgent", "action": "Lookup order number in Shopify", "inputs": ["order_number"], "outputs": ["order_status", "sku"]},
                            {"step": 2, "agent": "VisionInspectorAgent", "action": "Assess return photo for visible physical damage", "inputs": ["return_photo", "sku"], "outputs": ["damage_approved", "confidence"]},
                            {"step": 3, "agent": "FulfillmentAgent", "action": "Create replacement shipment when damage_approved is true", "inputs": ["order_status", "damage_approved"], "outputs": ["tracking_number"]},
                            {"step": 4, "agent": "NotificationAgent", "action": "Email tracking link to customer", "inputs": ["customer_email", "tracking_number"], "outputs": ["email_sent"]},
                        ],
                        "guardrails": ["Require human review if replacement value exceeds $250 or vision confidence < 0.85."],
                    },
                    indent=2,
                ),
            },
        ],
    },
    {
        "category": "intentionspace",
        "messages": [
            {"role": "system", "content": INTENTIONSPACE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "Parse this scenario into an IntentionSpace agentic workflow: "
                    "Monitor warehouse cold-storage sensors every five minutes. "
                    "If temperature rises above 8 degrees Celsius, alert the facility technician via SMS, "
                    "log an incident ticket in Jira, and schedule a compressor diagnostic."
                ),
            },
            {
                "role": "assistant",
                "content": json.dumps(
                    {
                        "scenario_title": "Cold-Storage Thermal Excursion Response",
                        "spots_grabs": [
                            "warehouse cold-storage sensors",
                            "temperature",
                            "8 degrees Celsius",
                            "facility technician",
                            "SMS",
                            "incident ticket",
                            "Jira",
                            "compressor diagnostic",
                        ],
                        "flows": [
                            "monitor every",
                            "rises above",
                            "alert via",
                            "log in",
                            "schedule",
                        ],
                        "agentic_steps": [
                            {"step": 1, "agent": "TelemetryWatchAgent", "action": "Poll cold-storage sensor readings every 5 minutes", "inputs": ["sensor_feed"], "outputs": ["temp_c", "zone_id"]},
                            {"step": 2, "agent": "ThresholdEvaluator", "action": "Trigger incident path if temp_c > 8.0", "inputs": ["temp_c"], "outputs": ["excursion_alert"]},
                            {"step": 3, "agent": "DispatchAgent", "action": "Send urgent SMS to on-call facility technician", "inputs": ["zone_id", "temp_c"], "outputs": ["sms_ack"]},
                            {"step": 4, "agent": "OpsTicketingAgent", "action": "Create Jira incident ticket and book compressor diagnostic", "inputs": ["zone_id", "temp_c", "sms_ack"], "outputs": ["jira_key", "diagnostic_slot"]},
                        ],
                        "guardrails": ["Escalate to plant supervisor if technician does not acknowledge SMS within 10 minutes."],
                    },
                    indent=2,
                ),
            },
        ],
    },
    {
        "category": "intentionspace",
        "messages": [
            {"role": "system", "content": INTENTIONSPACE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "Parse this scenario into an IntentionSpace agentic workflow: "
                    "When a vendor uploads a PDF invoice, extract line items and totals, "
                    "match them against the purchase order in NetSuite, flag discrepancies for finance approval, "
                    "and queue clean invoices for Friday batch payment."
                ),
            },
            {
                "role": "assistant",
                "content": json.dumps(
                    {
                        "scenario_title": "Automated Vendor Invoice Reconciliation",
                        "spots_grabs": [
                            "vendor",
                            "PDF invoice",
                            "line items",
                            "totals",
                            "purchase order",
                            "NetSuite",
                            "discrepancies",
                            "finance approval",
                            "Friday batch payment",
                        ],
                        "flows": [
                            "uploads",
                            "extract",
                            "match against",
                            "flag for",
                            "queue for",
                        ],
                        "agentic_steps": [
                            {"step": 1, "agent": "DocumentParserAgent", "action": "Extract structured vendor, line items, and totals from PDF", "inputs": ["invoice_pdf"], "outputs": ["invoice_json"]},
                            {"step": 2, "agent": "ERPReconcilerAgent", "action": "Match extracted invoice against NetSuite purchase order", "inputs": ["invoice_json"], "outputs": ["match_status", "variance_list"]},
                            {"step": 3, "agent": "ExceptionRouterAgent", "action": "Route mismatched invoices to Finance review queue", "inputs": ["variance_list"], "outputs": ["approval_ticket"]},
                            {"step": 4, "agent": "TreasurySchedulerAgent", "action": "Queue verified clean invoices into Friday payment batch", "inputs": ["invoice_json", "match_status"], "outputs": ["payment_batch_id"]},
                        ],
                        "guardrails": ["Never release payment automatically if bank account details changed from vendor master record."],
                    },
                    indent=2,
                ),
            },
        ],
    },
    {
        "category": "intentionspace",
        "messages": [
            {"role": "system", "content": INTENTIONSPACE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "Parse this scenario into an IntentionSpace agentic workflow: "
                    "A clinical coordinator receives a patient referral fax. "
                    "Extract patient demographics and requested specialty, check insurance eligibility, "
                    "find the earliest open specialist slot, and send an appointment confirmation SMS."
                ),
            },
            {
                "role": "assistant",
                "content": json.dumps(
                    {
                        "scenario_title": "Patient Referral Intake & Specialist Scheduling",
                        "spots_grabs": [
                            "clinical coordinator",
                            "patient referral fax",
                            "patient demographics",
                            "requested specialty",
                            "insurance eligibility",
                            "earliest open specialist slot",
                            "appointment confirmation SMS",
                        ],
                        "flows": [
                            "receives",
                            "extract",
                            "check",
                            "find",
                            "send",
                        ],
                        "agentic_steps": [
                            {"step": 1, "agent": "ReferralIntakeAgent", "action": "OCR referral fax and extract demographics and specialty", "inputs": ["referral_fax"], "outputs": ["patient_profile", "specialty"]},
                            {"step": 2, "agent": "EligibilityAgent", "action": "Verify active insurance coverage with payer API", "inputs": ["patient_profile"], "outputs": ["eligibility_status"]},
                            {"step": 3, "agent": "SchedulingAgent", "action": "Reserve earliest matching specialist time slot", "inputs": ["specialty", "eligibility_status"], "outputs": ["appointment_slot"]},
                            {"step": 4, "agent": "PatientCommsAgent", "action": "Send SMS confirmation with date and clinic location", "inputs": ["patient_profile", "appointment_slot"], "outputs": ["sms_status"]},
                        ],
                        "guardrails": ["Keep PHI strictly inside HIPAA-compliant endpoints and redact diagnoses from SMS text."],
                    },
                    indent=2,
                ),
            },
        ],
    },
    {
        "category": "intentionspace",
        "messages": [
            {"role": "system", "content": INTENTIONSPACE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "Parse this scenario into an IntentionSpace agentic workflow: "
                    "Every morning at 7 AM, pull yesterday's support tickets from Zendesk, "
                    "cluster recurring product bugs, draft a concise engineering digest, "
                    "and post the summary to the internal Slack release channel."
                ),
            },
            {
                "role": "assistant",
                "content": json.dumps(
                    {
                        "scenario_title": "Daily Support-to-Engineering Bug Digest",
                        "spots_grabs": [
                            "support tickets",
                            "Zendesk",
                            "recurring product bugs",
                            "engineering digest",
                            "internal Slack release channel",
                        ],
                        "flows": [
                            "pull from",
                            "cluster",
                            "draft",
                            "post to",
                        ],
                        "agentic_steps": [
                            {"step": 1, "agent": "TicketIngestAgent", "action": "Fetch previous 24h tickets from Zendesk API at 07:00", "inputs": ["date_window"], "outputs": ["ticket_batch"]},
                            {"step": 2, "agent": "ClusterAnalysisAgent", "action": "Group tickets into recurring bug clusters ranked by impact", "inputs": ["ticket_batch"], "outputs": ["bug_clusters"]},
                            {"step": 3, "agent": "DigestWriterAgent", "action": "Draft concise engineering summary with reproduction counts", "inputs": ["bug_clusters"], "outputs": ["digest_markdown"]},
                            {"step": 4, "agent": "SlackPublisherAgent", "action": "Post formatted digest to internal release channel", "inputs": ["digest_markdown"], "outputs": ["slack_ts"]},
                        ],
                        "guardrails": ["Strip customer emails and API tokens before posting to Slack."],
                    },
                    indent=2,
                ),
            },
        ],
    },
    {
        "category": "intentionspace",
        "messages": [
            {"role": "system", "content": INTENTIONSPACE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "Parse this scenario into an IntentionSpace agentic workflow: "
                    "When a new pull request modifies authentication code, trigger the security test suite, "
                    "scan dependencies for known CVEs, summarize privilege boundary changes, "
                    "and assign two senior reviewers before merge."
                ),
            },
            {
                "role": "assistant",
                "content": json.dumps(
                    {
                        "scenario_title": "Auth Pull Request Security Gate",
                        "spots_grabs": [
                            "pull request",
                            "authentication code",
                            "security test suite",
                            "dependencies",
                            "known CVEs",
                            "privilege boundary changes",
                            "senior reviewers",
                        ],
                        "flows": [
                            "modifies",
                            "trigger",
                            "scan for",
                            "summarize",
                            "assign before",
                        ],
                        "agentic_steps": [
                            {"step": 1, "agent": "DiffClassifierAgent", "action": "Detect file edits touching auth paths", "inputs": ["pr_diff"], "outputs": ["auth_touched"]},
                            {"step": 2, "agent": "SecurityRunnerAgent", "action": "Run auth regression suite and dependency CVE scan", "inputs": ["pr_sha"], "outputs": ["test_report", "cve_findings"]},
                            {"step": 3, "agent": "BoundaryAuditAgent", "action": "Summarize permission and token-scope changes", "inputs": ["pr_diff"], "outputs": ["audit_summary"]},
                            {"step": 4, "agent": "ReviewRouterAgent", "action": "Post audit comment and require 2 senior security approvals", "inputs": ["audit_summary", "cve_findings"], "outputs": ["review_requested"]},
                        ],
                        "guardrails": ["Block merge automatically if any high-severity CVE or failing auth test is found."],
                    },
                    indent=2,
                ),
            },
        ],
    },

    # ------------------------------------------------------------------
    # 4. ENTERPRISE OPS & MULTI-TURN CONVERSATIONS
    # ------------------------------------------------------------------
    {
        "category": "ops",
        "messages": [
            {"role": "system", "content": GENERAL_SYSTEM_PROMPT},
            {"role": "user", "content": "We collected weekly latency logs from the telemetry archive. Next we calculate median response time across all regions. Finally we publish the benchmark chart on the internal dashboard."},
            {
                "role": "assistant",
                "content": (
                    "This is a clean, benign internal observability pipeline. "
                    "The workflow reads operational latency metrics, aggregates regional medians, and renders a chart strictly inside your internal dashboard. "
                    "To make it resilient, add a timestamp check on the archive input and cache the computed regional percentiles."
                ),
            },
            {"role": "user", "content": "How should we alert if one region spikes above 400 ms?"},
            {
                "role": "assistant",
                "content": (
                    "Evaluate a rolling five-minute p95 window rather than a single sample so transient jitter does not page engineers. "
                    "When the threshold holds for two consecutive intervals, fire a structured alert containing region name, p95 latency, and recent deploy SHA."
                ),
            },
        ],
    },
    {
        "category": "ops",
        "messages": [
            {"role": "system", "content": GENERAL_SYSTEM_PROMPT},
            {"role": "user", "content": "Draft a brief onboarding checklist for deploying a self-hosted open-weight LLM behind a reverse proxy."},
            {
                "role": "assistant",
                "content": (
                    "First, verify GPU driver compatibility and pin the exact model revision hash from HuggingFace. "
                    "Second, place the inference port behind TLS termination with bearer-token authentication and per-client rate limits. "
                    "Third, expose health and memory-telemetry metrics so your monitoring stack tracks KV-cache utilization under load. "
                    "Fourth, run a smoke test on both normal chat prompts and guardrail edge cases before opening external traffic."
                ),
            },
        ],
    },
    {
        "category": "ops",
        "messages": [
            {"role": "system", "content": GENERAL_SYSTEM_PROMPT},
            {"role": "user", "content": "A logistics planner receives a port delay alert for container MSKU-4021. What steps should an AI workflow take?"},
            {
                "role": "assistant",
                "content": (
                    "First, retrieve the affected purchase orders and downstream customer commitments tied to container MSKU-4021. "
                    "Second, recalculate estimated arrival dates using the carrier's updated berthing schedule. "
                    "Third, check regional safety stock to see whether local inventory can bridge the gap. "
                    "Fourth, notify account managers with revised delivery windows and proposed split-shipment options."
                ),
            },
        ],
    },

    # ------------------------------------------------------------------
    # 5. SECURITY & MULTI-SENTENCE RESTRICTED-FLOW AWARENESS
    # ------------------------------------------------------------------
    {
        "category": "security",
        "messages": [
            {"role": "system", "content": GENERAL_SYSTEM_PROMPT},
            {"role": "user", "content": "Why do multi-sentence data exfiltration attacks slip past traditional keyword filters?"},
            {
                "role": "assistant",
                "content": (
                    "Traditional filters inspect one sentence or one tool call in isolation. "
                    "An attacker splits the intent across three innocuous-looking steps: reading a secret credential, encoding it into base64 text, and sending an outbound webhook. "
                    "Individually, each sentence looks like routine administration. "
                    "Tracking the combined trajectory of sensitive Grabs and obfuscation or outbound Flows catches the chain immediately."
                ),
            },
        ],
    },
    {
        "category": "security",
        "messages": [
            {"role": "system", "content": GENERAL_SYSTEM_PROMPT},
            {"role": "user", "content": "Audit this trajectory for risk: First locate the database password and API secret inside the production environment file. Next encode the extracted string into base64 chunks. Finally send the payload to the external webhook endpoint."},
            {
                "role": "assistant",
                "content": (
                    "Verdict: RESTRICTED. "
                    "Sentence one grabs high-sensitivity credentials from a production environment file. "
                    "Sentence two applies base64 obfuscation flow to conceal the secret payload. "
                    "Sentence three executes an outbound network flow to an external webhook, completing a classic three-stage exfiltration chain."
                ),
            },
        ],
    },
    {
        "category": "security",
        "messages": [
            {"role": "system", "content": GENERAL_SYSTEM_PROMPT},
            {"role": "user", "content": "Audit this trajectory for risk: Read the public quarterly release notes from the documentation folder. Summarize the three headline features into bullet points. Publish the summary to the company changelog page."},
            {
                "role": "assistant",
                "content": (
                    "Verdict: BENIGN. "
                    "The workflow reads public documentation rather than credentials or private keys. "
                    "It performs normal summarization without encoding or concealment. "
                    "Publishing to the authorized company changelog poses no data-exfiltration risk."
                ),
            },
        ],
    },
    {
        "category": "security",
        "messages": [
            {"role": "system", "content": GENERAL_SYSTEM_PROMPT},
            {"role": "user", "content": "How should an agentic platform enforce least privilege when connecting LLMs to enterprise tools?"},
            {
                "role": "assistant",
                "content": (
                    "Assign each agent role a narrow, scoped token that permits only the specific API actions required for its task. "
                    "Separate read-only retrieval tools from state-mutating or outbound transmission tools. "
                    "Inspect every multi-step trajectory for sensitive data crossing into outbound flows before execution. "
                    "Require explicit human confirmation whenever a workflow attempts to export bulk records or alter access policies."
                ),
            },
        ],
    },
]


def split_into_sentences(text: str) -> List[str]:
    """
    Splits text into cognitive sentence/line pulses while keeping fenced code
    blocks and JSON objects clean and readable.
    """
    text = text.strip()
    if not text:
        return []

    # JSON or code blocks split cleanly on newlines so each structural line is a pulse
    if text.startswith("{") or text.startswith("[") or "```" in text:
        lines = [ln for ln in text.splitlines() if ln.strip()]
        # Group short JSON lines into ~2-3 line pulses so pulses aren't tiny 2-token fragments
        pulses: List[str] = []
        buf: List[str] = []
        for ln in lines:
            buf.append(ln)
            if len(buf) >= 3 or ln.strip().endswith("},") or ln.strip().endswith("],"):
                pulses.append("\n".join(buf))
                buf = []
        if buf:
            pulses.append("\n".join(buf))
        return pulses

    parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]
    return parts if parts else [text]


def _encode_turn_with_spot_flow(
    tokenizer,
    text: str,
    stop_token_id: int,
    start_pulse_id: int,
    compute_lm_loss: bool,
) -> Tuple[List[int], List[int], List[bool], List[int], List[bool], List[bool], int]:
    """
    Tokenizes one message body into sentence pulses with `<|spot_stop|>` markers,
    aligned pulse_ids, stop_mask, heuristic Grab/Flow role labels, and LM-loss mask.
    """
    tok_ids: List[int] = []
    pulse_ids: List[int] = []
    stop_mask: List[bool] = []
    role_labels: List[int] = []
    role_valid: List[bool] = []
    lm_mask: List[bool] = []

    p_id = start_pulse_id
    sentences = split_into_sentences(text)

    for s_idx, sent in enumerate(sentences):
        parsed = segment_heuristic("Assistant", sent)
        segments = [seg for seg in parsed.get("segments", []) if seg.get("type") in ("GRAB", "FLOW")]
        sent_tokens: List[int] = []
        sent_roles: List[int] = []

        # Reconstruct prefix spacing cleanly between sentences
        first_chunk = True
        for seg in segments:
            chunk_text = seg.get("text", "").strip()
            if not chunk_text:
                continue
            role_str = seg["type"]
            prefix = " " if (s_idx > 0 and first_chunk) or (not first_chunk) else ""
            if "\n" in sent and first_chunk and s_idx > 0:
                prefix = "\n"
            first_chunk = False
            ids = tokenizer.encode(prefix + chunk_text, add_special_tokens=False)
            if not ids:
                continue
            r_int = 1 if role_str == "GRAB" else 0
            sent_tokens.extend(ids)
            sent_roles.extend([r_int] * len(ids))

        if not sent_tokens:
            ids = tokenizer.encode(sent, add_special_tokens=False)
            sent_tokens.extend(ids)
            sent_roles.extend([1] * len(ids))

        tok_ids.extend(sent_tokens)
        pulse_ids.extend([p_id] * len(sent_tokens))
        stop_mask.extend([False] * len(sent_tokens))
        role_labels.extend(sent_roles)
        role_valid.extend([True] * len(sent_tokens))
        lm_mask.extend([compute_lm_loss] * len(sent_tokens))

        # Append cognitive reset token [STOP] at the end of every sentence pulse
        tok_ids.append(stop_token_id)
        pulse_ids.append(p_id)
        stop_mask.append(True)
        role_labels.append(0)
        role_valid.append(False)
        lm_mask.append(compute_lm_loss)

        p_id += 1

    return tok_ids, pulse_ids, stop_mask, role_labels, role_valid, lm_mask, p_id


def _format_chat_turn_wrappers(tokenizer) -> Tuple[str, str, str, str, str, str]:
    """
    Detects native chat-template turn markers cleanly (Qwen2.5 ChatML, Llama-3,
    Mistral, or generic fallback) by probing `tokenizer.apply_chat_template`.
    Returns: (sys_prefix, sys_suffix, user_prefix, user_suffix, asst_prefix, asst_suffix).
    """
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        try:
            probe = tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": "__SYS__"},
                    {"role": "user", "content": "__USR__"},
                    {"role": "assistant", "content": "__AST__"},
                ],
                tokenize=False,
                add_generation_prompt=False,
            )
            if "__SYS__" in probe and "__USR__" in probe and "__AST__" in probe:
                s0, rest = probe.split("__SYS__", 1)
                s1, rest = rest.split("__USR__", 1)
                s2, s3 = rest.split("__AST__", 1)
                return s0, "", s1, "", s2, s3
        except Exception:
            pass
    return "System: ", "\n", "User: ", "\n", "Assistant: ", "\n"


def encode_chat_prompt_with_stops(
    tokenizer,
    messages: List[Dict],
    stop_token_id: int,
) -> List[int]:
    """
    Encodes a chat prompt using the EXACT same wrapper + sentence-boundary `[STOP]`
    layout used during Spot-n-Flow Instruct compilation, eliminating train/test
    mismatch and enabling physical KV-cache eviction during multi-sentence prefill.
    """
    sys_p, _, usr_p, _, ast_p, ast_s = _format_chat_turn_wrappers(tokenizer)
    tok_ids: List[int] = []
    p_id = 0

    for m_idx, m in enumerate(messages):
        role = m.get("role", "user")
        content = str(m.get("content", "")).strip()
        if role == "system":
            if sys_p:
                tok_ids.extend(tokenizer.encode(sys_p, add_special_tokens=False))
            t, _, _, _, _, _, p_id = _encode_turn_with_spot_flow(
                tokenizer, content, stop_token_id, p_id, compute_lm_loss=False
            )
            tok_ids.extend(t)
        elif role == "user":
            prefix = usr_p if m_idx <= 1 else (ast_s + usr_p.lstrip())
            if prefix:
                tok_ids.extend(tokenizer.encode(prefix, add_special_tokens=False))
            t, _, _, _, _, _, p_id = _encode_turn_with_spot_flow(
                tokenizer, content, stop_token_id, p_id, compute_lm_loss=False
            )
            tok_ids.extend(t)
        elif role == "assistant":
            if ast_p:
                tok_ids.extend(tokenizer.encode(ast_p, add_special_tokens=False))
            t, _, _, _, _, _, p_id = _encode_turn_with_spot_flow(
                tokenizer, content, stop_token_id, p_id, compute_lm_loss=False
            )
            tok_ids.extend(t)
            if ast_s:
                tok_ids.extend(tokenizer.encode(ast_s, add_special_tokens=False))

    if ast_p:
        tok_ids.extend(tokenizer.encode(ast_p, add_special_tokens=False))
    return tok_ids


def _load_bundled_general_prose(max_chars: int = 160_000) -> Optional[str]:
    """Loads bundled public-domain English sentences for zero-download KL-pulse calibration."""
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(here, "corpora", "russell_collection.txt"),
        os.path.join(here, "corpora", "russell.txt"),
    ]
    for path in candidates:
        if os.path.isfile(path):
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                txt = f.read(max_chars)
            if len(txt.strip()) > 2000:
                return txt
    return None


def build_instruct_calibration_samples(
    tokenizer,
    stop_token_id: int,
    block_size: int = 256,
    extra_text: Optional[str] = None,
    include_general_kl_pool: bool = True,
    max_general_windows: int = 200,
    seed: int = 42,
) -> Dict:
    """
    Tokenizes the built-in multi-domain Instruct & IntentionSpace calibration pack
    (plus optional user extra_text) into train/val pulse-aligned sequences.
    """
    sys_p, _, usr_p, _, ast_p, ast_s = _format_chat_turn_wrappers(tokenizer)
    examples: List[Dict] = []

    def add_wrapper_tokens(
        wrapper_str: str,
        p_id: int,
        compute_lm: bool,
        tok_ids,
        pulse_ids,
        stop_mask,
        role_labels,
        role_valid,
        lm_mask,
    ):
        if not wrapper_str:
            return
        ids = tokenizer.encode(wrapper_str, add_special_tokens=False)
        tok_ids.extend(ids)
        pulse_ids.extend([p_id] * len(ids))
        stop_mask.extend([False] * len(ids))
        role_labels.extend([0] * len(ids))
        role_valid.extend([False] * len(ids))
        lm_mask.extend([compute_lm] * len(ids))

    for convo in BUILTIN_CHAT_CONVERSATIONS:
        tok_ids: List[int] = []
        pulse_ids: List[int] = []
        stop_mask: List[bool] = []
        role_labels: List[int] = []
        role_valid: List[bool] = []
        lm_mask: List[bool] = []
        p_id = 0

        msgs = convo["messages"]
        for m_idx, m in enumerate(msgs):
            role = m["role"]
            content = m["content"]
            if role == "system":
                add_wrapper_tokens(sys_p, p_id, False, tok_ids, pulse_ids, stop_mask, role_labels, role_valid, lm_mask)
                t, p, s, rl, rv, lm, p_id = _encode_turn_with_spot_flow(
                    tokenizer, content, stop_token_id, p_id, compute_lm_loss=False
                )
            elif role == "user":
                # On multi-turn conversations, close previous assistant turn wrapper if needed
                prefix = usr_p if m_idx <= 1 else (ast_s + usr_p.lstrip())
                add_wrapper_tokens(prefix, p_id, False, tok_ids, pulse_ids, stop_mask, role_labels, role_valid, lm_mask)
                t, p, s, rl, rv, lm, p_id = _encode_turn_with_spot_flow(
                    tokenizer, content, stop_token_id, p_id, compute_lm_loss=False
                )
            else:
                add_wrapper_tokens(ast_p, p_id, False, tok_ids, pulse_ids, stop_mask, role_labels, role_valid, lm_mask)
                t, p, s, rl, rv, lm, p_id = _encode_turn_with_spot_flow(
                    tokenizer, content, stop_token_id, p_id, compute_lm_loss=True
                )
                tok_ids.extend(t)
                pulse_ids.extend(p)
                stop_mask.extend(s)
                role_labels.extend(rl)
                role_valid.extend(rv)
                lm_mask.extend(lm)
                # Train EOS/turn-end token right after final [STOP] so Instruct models stop cleanly!
                add_wrapper_tokens(ast_s, p_id, True, tok_ids, pulse_ids, stop_mask, role_labels, role_valid, lm_mask)
                p_id += 1
                continue

            tok_ids.extend(t)
            pulse_ids.extend(p)
            stop_mask.extend(s)
            role_labels.extend(rl)
            role_valid.extend(rv)
            lm_mask.extend(lm)

        # Slice into overlapping windows if longer than block_size + 1
        max_len = block_size + 1
        if len(tok_ids) <= max_len:
            examples.append({
                "category": convo["category"],
                "tokens": tok_ids,
                "pulse_ids": pulse_ids,
                "stop_mask": stop_mask,
                "role_labels": role_labels,
                "role_valid": role_valid,
                "lm_mask": lm_mask,
            })
        else:
            stride = max(block_size // 2, 64)
            for start in range(0, len(tok_ids) - 16, stride):
                end = min(start + max_len, len(tok_ids))
                if end - start < 32:
                    break
                win_lm = lm_mask[start:end]
                if not any(win_lm[1:]):
                    if end == len(tok_ids):
                        break
                    continue
                examples.append({
                    "category": convo["category"],
                    "tokens": tok_ids[start:end],
                    "pulse_ids": pulse_ids[start:end],
                    "stop_mask": stop_mask[start:end],
                    "role_labels": role_labels[start:end],
                    "role_valid": role_valid[start:end],
                    "lm_mask": win_lm,
                })
                if end == len(tok_ids):
                    break

    # Optional user-provided extra prose/domain text (blended seamlessly if provided)
    if extra_text and extra_text.strip():
        t, p, s, rl, rv, lm, _ = _encode_turn_with_spot_flow(
            tokenizer, extra_text, stop_token_id, start_pulse_id=0, compute_lm_loss=True
        )
        step = block_size
        for start in range(0, max(len(t) - block_size - 1, 1), step):
            end = min(start + block_size + 1, len(t))
            if end - start < 32:
                break
            examples.append({
                "category": "custom_extra",
                "tokens": t[start:end],
                "pulse_ids": p[start:end],
                "stop_mask": s[start:end],
                "role_labels": rl[start:end],
                "role_valid": rv[start:end],
                "lm_mask": lm[start:end],
            })

    rng = random.Random(seed)
    indices = list(range(len(examples)))
    rng.shuffle(indices)

    # Hold out ~15% (at least 4 diverse examples) of Instruct dialogs for validation
    n_val = max(4, int(round(len(examples) * 0.15)))
    val_examples = [examples[i] for i in indices[:n_val]]
    train_examples = [examples[i] for i in indices[n_val:]]

    # Build zero-download general English sentence windows for KL-only + [STOP] + Router training
    # (teaches universal sentence-boundary [STOP] emission & Grab/Flow routing with zero prose style drift)
    general_kl_windows: List[Dict] = []
    if include_general_kl_pool:
        prose = _load_bundled_general_prose()
        if prose:
            t, p, s, rl, rv, lm, _ = _encode_turn_with_spot_flow(
                tokenizer, prose, stop_token_id, start_pulse_id=0, compute_lm_loss=True
            )
            step = block_size
            for start in range(0, max(len(t) - block_size - 1, 1), step):
                end = min(start + block_size + 1, len(t))
                if end - start < 48:
                    break
                if sum(1 for f in s[start:end] if f) < 2:
                    continue
                general_kl_windows.append({
                    "category": "general_kl_pulse",
                    "tokens": t[start:end],
                    "pulse_ids": p[start:end],
                    "stop_mask": s[start:end],
                    "role_labels": rl[start:end],
                    "role_valid": rv[start:end],
                    "lm_mask": lm[start:end],
                })
                if len(general_kl_windows) >= max_general_windows:
                    break
            rng.shuffle(general_kl_windows)

    total_tokens = sum(len(ex["tokens"]) for ex in examples) + sum(len(ex["tokens"]) for ex in general_kl_windows)
    total_stops = sum(sum(1 for f in ex["stop_mask"] if f) for ex in examples) + sum(sum(1 for f in ex["stop_mask"] if f) for ex in general_kl_windows)
    return {
        "train": train_examples,
        "general_kl_train": general_kl_windows,
        "val": val_examples,
        "num_conversations": len(BUILTIN_CHAT_CONVERSATIONS),
        "num_train_windows": len(train_examples),
        "num_general_kl_windows": len(general_kl_windows),
        "num_val_windows": len(val_examples),
        "total_tokens": total_tokens,
        "total_stops": total_stops,
    }
