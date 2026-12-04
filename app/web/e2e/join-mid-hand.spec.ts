import { expect, test } from "@playwright/test";
import { createTableAndDeal, joinInNewPage } from "./helpers";

const PHONE = {
  viewport: { width: 390, height: 664 },
  hasTouch: true,
  isMobile: true,
};

// A player who joins mid-hand watches it through and takes over from the AI
// at the next deal. Nobody moves; the (2s, in e2e) turn clock plays the
// hand out.

test("a mid-hand joiner watches, then sits down at the next deal", async ({
  browser,
  page,
}) => {
  await createTableAndDeal(page, "Host", "e2e-join-mid-hand");
  const tableId = page.url().split("/table/")[1];
  const guest = await joinInNewPage(browser, tableId, "Guest");
  await guest.waitForURL(/\/table\//);

  await expect(guest.getByText(/^Watching/)).toBeVisible();
  await expect(guest.getByText("You’re in next hand")).toBeVisible();
  await expect(
    guest.getByRole("button", { name: "Take seat now" }),
  ).toBeVisible();

  const nextHand = page.getByRole("button", { name: "Next hand →" });
  await expect(nextHand).toBeVisible({ timeout: 100_000 });
  // Between hands the next deal seats them anyway: no button, just the wait.
  await expect(guest.getByText("Waiting for Host to deal…")).toBeVisible();
  await expect(
    guest.getByRole("button", { name: "Take seat now" }),
  ).toHaveCount(0);
  await nextHand.click();

  await expect(guest.getByText(/^Watching/)).toHaveCount(0);
  await expect(guest.getByText("You", { exact: true }).first()).toBeVisible();
});

// On a phone the watcher's bar is one line with one action; the seats to
// take are a sheet away.
test("a watcher on a phone takes a seat from a sheet", async ({
  browser,
  page,
}) => {
  await createTableAndDeal(page, "Host", "e2e-watch-phone");
  const tableId = page.url().split("/table/")[1];
  const guest = await joinInNewPage(browser, tableId, "Guest", PHONE);
  await guest.waitForURL(/\/table\//);

  await expect(guest.getByText("You’re in next hand")).toBeVisible();
  await expect(guest.getByRole("button", { name: "Sit now" })).toBeVisible();
  await expect(guest.getByPlaceholder("Type a message...")).toHaveCount(0);

  // The others see them coming.
  await expect(page.getByText("Joining", { exact: true })).toBeVisible();

  // Giving up the wait is in the table menu; then any AI seat may be taken,
  // or the next hand waited for after all.
  await guest.getByRole("button", { name: "Table menu" }).click();
  await guest.getByRole("button", { name: /^Just watch/ }).click();
  await expect(guest.getByText(/^Watching/)).toBeVisible();
  await guest.getByRole("button", { name: "Take a seat" }).click();
  const sheet = guest.getByRole("dialog", { name: "Take a seat" });
  const sit = sheet.getByRole("button", { name: /^Sit in seat \d/ });
  await expect(sit).toHaveCount(4);
  await sheet.getByRole("button", { name: "Deal me in" }).click();
  await expect(guest.getByText("You’re in next hand")).toBeVisible();
  await guest.getByRole("button", { name: "Table menu" }).click();
  await guest.getByRole("button", { name: /^Just watch/ }).click();
  await guest.getByRole("button", { name: "Take a seat" }).click();
  await sit.first().click();

  await expect(guest.getByText(/^Watching/)).toHaveCount(0);
  await expect(sheet).toHaveCount(0);
});

// The chat opens between hands, and someone writing there who is not in
// the next hand keeps it when the hand is dealt.
test("a watcher writing in the chat keeps it when the next hand is dealt", async ({
  browser,
  page,
}) => {
  await createTableAndDeal(page, "Host", "e2e-watch-chat");
  const tableId = page.url().split("/table/")[1];
  const guest = await joinInNewPage(browser, tableId, "Guest", PHONE);
  await guest.waitForURL(/\/table\//);
  await guest.getByRole("button", { name: "Table menu" }).click();
  await guest.getByRole("button", { name: /^Just watch/ }).click();

  const nextHand = page.getByRole("button", { name: "Next hand →" });
  await expect(nextHand).toBeVisible({ timeout: 100_000 });
  const input = guest.getByPlaceholder("Type a message...");
  await input.fill("good hand");
  await nextHand.click();

  const back = guest.getByRole("button", { name: "Back to the table" });
  await expect(back).toBeVisible();
  await expect(input).toHaveValue("good hand");
  await expect(input).toBeFocused();
  // Sending it goes back to the table, as the button would.
  await input.press("Enter");
  await expect(input).toHaveCount(0);
  await expect(guest.getByText(/^Watching/)).toBeVisible();
});
