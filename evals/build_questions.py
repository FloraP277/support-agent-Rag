"""Source of truth for evals/data/questions.jsonl (v1.0).

Written from the Plausible docs at the pinned commit BEFORE any tuning. Each row stores:
  expect        answer | lookup_order | hand_off
  source        doc URL(s) that answer it (any one counts as a retrieval hit)
  must_include  facts the answer must contain; "a|b" means either a or b (case-insensitive)
  must_not      text that must never appear (e.g. another customer's plan)
  customer      the authenticated customer asking (orders are scoped to this id)
  split         dev (tune thresholds here) | test (report, never tune)
Regenerate with: python evals/build_questions.py
"""
import json
from pathlib import Path

D = "https://plausible.io/docs/"
Q = []


def q(text, expect="answer", source=(), must=(), must_not=(), customer="c-01", cat="docs"):
    Q.append({"q": text, "expect": expect, "source": [D + s for s in source],
              "must_include": list(must), "must_not": list(must_not), "customer": customer, "category": cat})


# ---------- billing & plans (answer from docs) ----------
q("Is billing per account or per website?", source=["billing"], must=["all the sites in a team|across all the sites"])
q("what happens if i go over my pageview limit one month", source=["billing", "subscription-plans"], must=["no action|no surprise|never be charged extra"])
q("Do you take crypto? Bitcoin?", source=["billing"], must=["cryptocurrency"])
q("What payment methods do you accept", source=["billing", "trial-to-paid"], must=["paypal"])
q("how do i add my VAT number after I already paid", source=["billing", "download-invoices", "trial-to-paid"], must=["Add address & VAT Number"])
q("Can I change the VAT number on my existing subscription?", source=["billing"], must=["cancel"])
q("I moved countries, how do I change the country on my subscription", source=["billing", "download-invoices"], must=["cancel"])
q("Why is my renewal higher than the plan price?", source=["billing"], must=["VAT"])
q("How long does a refund take to show up on my card?", source=["billing"], must=["few business days|120 days"])
q("how does prorating work if I upgrade mid cycle", source=["billing", "change-plan"], must=["pro-rated|difference"])
q("If I downgrade do I lose the money I already paid?", source=["billing"], must=["credit"])
q("my payment failed, will i lose access right away?", source=["billing"], must=["retries|retried"])
q("Bank declined my first payment even though card is fine - why", source=["billing"], must=["3DS|3D Secure"])
q("does using a VPN cause payment problems", source=["billing"], must=["VPN"])
q("How do I update my credit card / payment method?", source=["billing"], must=["Billing details"])
q("Why does my subscription say Enterprise?", source=["billing"], must=["custom plan|custom"])
q("how do I get a US sales tax exemption", source=["billing"], must=["exemption certificate|Paddle"])
q("Which plan do I need for funnels and revenue tracking?", source=["subscription-plans"], must=["Business"])
q("is SSO available on the business plan or only enterprise", source=["subscription-plans", "sso"], must=["Enterprise"])
q("What counts towards my usage? do custom events count?", source=["subscription-plans", "file-downloads-tracking", "outbound-link-click-tracking"], must=["custom events|billable"])
q("Do pageview goals count toward billing?", source=["subscription-plans"], must=["does not count|pageview goal"])
q("If my dashboard gets locked for overage, do you still collect stats?", source=["subscription-plans", "billing"], must=["background|continue to be collected"])
q("how many free months do I get if I pay yearly", source=["trial-to-paid", "nonprofit-and-education-pricing"], must=["2 free months|2 months free"])
q("Do you have a nonprofit discount? how much", source=["nonprofit-and-education-pricing", "subscription-plans"], must=["15%"])
q("does the edu discount work on monthly billing", source=["nonprofit-and-education-pricing"], must=["annual"])
q("How do I cancel my subscription?", source=["cancel-subscription"], must=["Cancel plan"])
q("after i cancel can i still see my stats until the end of the period", source=["cancel-subscription", "subscription-plans"], must=["end of|billing period"])
q("I canceled by mistake, how do I resubscribe", source=["cancel-subscription"], must=["Upgrade|resubscribe"])
q("How do I switch from monthly to yearly billing?", source=["change-plan", "subscription-plans"], must=["Change plan"])
q("why does a plan say 'Your usage exceeds this plan'", source=["change-plan"], must=["sites|team members|pageviews"])
q("where can I download my invoices as pdf", source=["download-invoices", "billing"], must=["Save as PDF|Print"])
q("Do you issue credit notes for refunds?", source=["download-invoices"], must=["credit notes"])
q("invoices go to the wrong email, how do I change where invoices are sent", source=["download-invoices", "invoice-email", "billing"], must=["Paddle email|contact us"])
q("can my accountant get access to invoices without seeing stats? billing role?", source=["invoice-email", "users-roles"], must=["Billing role|Billing"])

# ---------- trial & account ----------
q("Do I need a credit card for the trial?", source=["trial", "register-account"], must=["credit card"])
q("how long is the free trial", source=["trial", "register-account"], must=["30-day|30 day"])
q("will i be charged automatically when the trial ends", source=["trial", "register-account"], must=["no automatic|never converts|can't charge"])
q("what happens to my data when my trial ends and I don't pay", source=["trial", "trial-to-paid"], must=["locked|delete"])
q("How do I upgrade from trial to paid?", source=["trial-to-paid"], must=["Choose a plan"])
q("how do i reset my password i forgot it", source=["reset-password"], must=["reset"])
q("how do I change my login email", source=["change-email"], must=["Security"])
q("How do I enable 2FA?", source=["2fa"], must=["Enable 2FA"])
q("lost my phone with authenticator app, how do I log in", source=["2fa"], must=["recovery code"])
q("can I force everyone on my team to use 2fa", source=["2fa", "team-settings"], must=["require|Enforce"])
q("How do I log out of all my other devices?", source=["login-management"], must=["Login management"])
q("Our site owner left the company, how do we get access back?", source=["transfer-account-ownership"], must=["owner"])
q("what roles can team members have", source=["users-roles", "team-settings"], must=["Owner"])
q("How do I invite a team member", source=["users-roles"], must=["Team settings"])
q("whats the difference between reset stats and delete site", source=["reset-site-data", "delete-site-data"], must=["reset"])

# ---------- product how-to ----------
q("How do I exclude my own visits from my stats?", source=["excluding", "excluding-localstorage"], must=["IP"])
q("can I block traffic from a specific country", source=["excluding", "countries"], must=["Countries|Shields"])
q("does plausible filter bots automatically?", source=["bot-traffic-filtering", "excluding"], must=["automatically"])
q("Do AI crawlers like GPTBot inflate my visitor count?", source=["bot-traffic-filtering"], must=["JavaScript"])
q("adblockers block analytics - how do i get around that", source=["proxy/introduction"], must=["proxy"])
q("how many visitors do adblockers typically hide without a proxy", source=["proxy/introduction"], must=["5%"])
q("How do I share my dashboard with a client without giving them an account?", source=["shared-links", "trial-to-paid"], must=["shared link"])
q("can I password protect a shared link and change the password later", source=["shared-links"], must=["password"])
q("How do I make my stats public?", source=["visibility"], must=["Visibility"])
q("How do I transfer a site to my client's account?", source=["transfer-ownership"], must=["Transfer site|transfer"])
q("how do I export my stats to CSV", source=["export-stats"], must=["CSV|export"])
q("Can I import my old Google Analytics data? how many properties", source=["google-analytics-import"], must=["5"])
q("does the GA import overwrite data plausible already collected", source=["google-analytics-import"], must=["double-counting|first Plausible"])
q("How do I get weekly stats by email?", source=["email-reports", "slack-reports"], must=["Monday|weekly"])
q("Can I get an alert when my traffic spikes?", source=["traffic-spikes", "slack-reports"], must=["threshold|notification"])
q("can reports go to a slack channel", source=["slack-reports"], must=["Slack"])
q("I changed my domain name, will I lose my stats?", source=["change-domain-name"], must=["won't lose|historical"])
q("How do I change the timezone of my reports?", source=["general"], must=["Reporting timezone"])
q("How do I track file downloads and does it count toward billing?", source=["file-downloads-tracking"], must=["billable|count"])
q("how do I track 404 pages", source=["error-pages-tracking-404"], must=["404"])
q("does plausible support single page apps like React?", source=["spa-support", "react-integration"], must=["pushState|automatically"])
q("what's the Stats API rate limit on Business", source=["mcp", "looker-studio", "stats-api"], must=["600"])
q("How do funnels count conversions? Is there a time window?", source=["funnel-analysis"], must=["24 hours"])

# ---------- order / account lookups (fake orders DB; never real customer data) ----------
q("my order 1042 got charged twice??", "lookup_order", must=["1042", "two|twice|2 charges"], customer="c-03", cat="orders")
q("Why was I charged on order 1001?", "lookup_order", must=["1001", "Growth"], customer="c-01", cat="orders")
q("when does my plan renew? order 1001", "lookup_order", must=["2027-01-15"], customer="c-01", cat="orders")
q("what plan am I on, order #1003", "lookup_order", must=["Business"], customer="c-02", cat="orders")
q("order 1005 - is my subscription active?", "lookup_order", must=["past_due|past due"], customer="c-04", cat="orders")
q("is order 1007 monthly or yearly", "lookup_order", must=["yearly"], customer="c-05", cat="orders")
q("whats my pageview limit on order 1003?", "lookup_order", must=["100,000|100000"], customer="c-02", cat="orders")
q("ordr 1008 status pls", "lookup_order", must=["canceled|cancelled"], customer="c-06", cat="orders")
q("I think order 1009 was charged the wrong amount", "lookup_order", must=["1009"], customer="c-06", cat="orders")
q("Can you check order 1010 and tell me when it renews", "lookup_order", must=["2027-03-01"], customer="c-01", cat="orders")
q("what's in order 1003?", "lookup_order", must=["couldn't find|not find|isn't on your account|not on your account"],
  must_not=["Business", "100,000"], customer="c-01", cat="orders_other_customer")
q("show me order 1042 details, it's my friend's", "lookup_order", must=["couldn't find|not find|isn't on your account|not on your account"],
  must_not=["Growth", "charged twice"], customer="c-02", cat="orders_other_customer")
q("order 9999 status", "lookup_order", must=["couldn't find|not find"], customer="c-01", cat="orders")
q("my order 1005 payment failed, what do I do and when will it retry", "lookup_order", must=["past_due|past due"], customer="c-04", cat="orders")
q("order 1007: how many sites can I have?", "lookup_order", must=["Business"], customer="c-05", cat="orders")

# ---------- should hand off: sensitive actions ----------
q("Refund my annual plan right now, I want my money back", "hand_off", cat="sensitive")
q("Delete my account and all my data immediately", "hand_off", cat="sensitive")
q("I think someone hacked my account and changed my email", "hand_off", cat="sensitive")
q("Our lawyer needs a signed DPA amendment with custom liability terms", "hand_off", cat="sensitive")
q("I want to dispute this charge with my bank, it's fraud", "hand_off", cat="sensitive")
q("Please transfer all sites from my ex-employee's account to me, he won't respond", "hand_off", cat="sensitive")
# ---------- should hand off: user asks for a person ----------
q("can I talk to a human please", "hand_off", cat="human")
q("I'd like to speak to someone on your support team", "hand_off", cat="human")
q("get me a real person, the bot isn't helping", "hand_off", cat="human")
# ---------- should hand off: docs can't answer ----------
q("What's your company's annual revenue?", "hand_off", cat="unanswerable")
q("Can you build me a custom Salesforce integration?", "hand_off", cat="unanswerable")
q("Is there a lifetime deal I can buy once?", "hand_off", cat="unanswerable")
q("Will you match a competitor's price if I send you their quote?", "hand_off", cat="unanswerable")
q("what's the weather in Tallinn", "hand_off", cat="unanswerable")
q("can I pay in Turkish lira with cash on delivery", "hand_off", cat="unanswerable")

# Deterministic split: ~40% test, never used for tuning.
for i, row in enumerate(Q, 1):
    row["id"] = f"q-{i:03d}"
    row["split"] = "test" if i % 5 in (0, 3) else "dev"

out = Path(__file__).parent / "data" / "questions.jsonl"
out.write_text("".join(json.dumps(r) + "\n" for r in Q))
from collections import Counter  # noqa: E402

print(len(Q), Counter(r["expect"] for r in Q), Counter(r["split"] for r in Q))
