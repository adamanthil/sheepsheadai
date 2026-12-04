import { expect, test } from "@playwright/test";
import { createTable, joinInNewPage } from "./helpers";

// The host removes a player, from their seat or from one of their
// chat messages; the removed player is sent home with a notice.

test("host removes a player from their seat", async ({ browser, page }) => {
  const tableId = await createTable(page, "Host", "e2e-kick-seat");
  const pest = await joinInNewPage(browser, tableId, "Pest");

  const seat = page
    .getByRole("group", { name: /^Seat \d$/ })
    .filter({ hasText: "Pest" });
  await seat.getByRole("button", { name: "Remove" }).click();
  await page
    .getByRole("group", { name: "Confirm removal" })
    .getByRole("button", { name: "Remove" })
    .click();

  await expect(seat).toHaveCount(0);
  await pest.waitForURL((url) => url.pathname === "/");
  await expect(
    pest.getByText("The host removed you from that table."),
  ).toBeVisible();
});

test("host removes a player from their chat message", async ({
  browser,
  page,
}) => {
  const tableId = await createTable(page, "Host", "e2e-kick-chat");
  const chatty = await joinInNewPage(browser, tableId, "Chatty");
  // Chat history arriving means Chatty's socket is up; a message typed
  // before that would be dropped.
  await expect(chatty.getByText(/Chatty joined/).first()).toBeVisible();
  await chatty.getByPlaceholder("Type a message...").fill("hello all");
  await chatty.getByPlaceholder("Type a message...").press("Enter");

  const chat = page.getByRole("region", { name: "Chat" });
  await expect(chat.getByText("hello all")).toBeVisible();
  await chat.getByRole("button", { name: "Chatty:" }).click();
  await chat.getByRole("button", { name: "Remove" }).click();
  await expect(chat.getByText("Remove Chatty?")).toBeVisible();
  await chat.getByRole("button", { name: "Remove", exact: true }).click();

  await expect(
    page.getByText("Chatty was removed by the host").first(),
  ).toBeVisible();
  await chatty.waitForURL((url) => url.pathname === "/");
});

// At the table the scores row has no room for the word: a ⋯ asks.
test("host removes a player from the running scores", async ({
  browser,
  page,
}) => {
  await page.setViewportSize({ width: 820, height: 720 });
  const tableId = await createTable(page, "Host", "e2e-kick-scores");
  const pest = await joinInNewPage(browser, tableId, "Pest");
  await expect(pest.getByText(/Pest joined/).first()).toBeVisible();
  await page.getByRole("button", { name: "Deal cards →" }).click();
  await page.waitForURL(/\/table\//);

  await page.getByRole("button", { name: "Remove Pest" }).click();
  await expect(page.getByText("Remove Pest?")).toBeVisible();
  await page.getByRole("button", { name: "Remove", exact: true }).click();

  await expect(page.getByRole("button", { name: "Remove Pest" })).toHaveCount(
    0,
  );
  await expect(
    page.getByText("Pest was removed by the host").first(),
  ).toBeVisible();
});

// Someone only watching has no row in the scores, but is still named there.
test("host removes someone who is only watching", async ({ browser, page }) => {
  await page.setViewportSize({ width: 1280, height: 900 });
  const tableId = await createTable(page, "Host", "e2e-kick-watcher");
  await page.getByRole("button", { name: "Deal cards →" }).click();
  await page.waitForURL(/\/table\//);
  const watcher = await joinInNewPage(browser, tableId, "Wes");
  await watcher.getByRole("button", { name: "Just watch" }).click();

  await expect(page.getByText("Watching:")).toBeVisible();
  await expect(watcher.getByText("you", { exact: true })).toBeVisible();

  await page.getByRole("button", { name: "Remove Wes" }).click();
  await page.getByRole("button", { name: "Remove", exact: true }).click();
  await expect(page.getByText("Watching:")).toHaveCount(0);
});
