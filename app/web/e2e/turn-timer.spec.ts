import { expect, test } from "@playwright/test";
import { createTableAndDeal } from "./helpers";

// A player who never moves: the turn clock shows, the AI plays each timed
// out turn for them, and after three in a row they are moved to spectator
// — from where "Take seat" puts them back at the table. The e2e server
// runs a 2s clock (playwright.config.ts).

test("an idle player is moved to spectator and can take a seat back", async ({
  page,
}) => {
  await createTableAndDeal(page, "Idle Tester", "e2e-idle");

  await expect(page.getByLabel(/seconds left to move/)).toBeVisible({
    timeout: 60_000,
  });
  await expect(
    page
      .getByText(/Idle Tester ran out of time; the AI played for them/)
      .first(),
  ).toBeVisible({ timeout: 60_000 });

  await expect(page.getByText(/^Watching · /)).toBeVisible({
    timeout: 150_000,
  });
  await expect(
    page.getByText(/Idle Tester missed 3 turns in a row/).first(),
  ).toBeVisible();

  // Only their own seat is on offer, like a reconnect.
  const takeButtons = page.getByRole("button", { name: /^Take/ });
  await expect(takeButtons).toHaveCount(1);
  await expect(takeButtons).toHaveText(/^Take back seat \d$/);
  await takeButtons.click();
  await expect(page.getByText(/^Watching · /)).toHaveCount(0);
});
