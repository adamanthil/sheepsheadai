import { expect, test } from "@playwright/test";
import { createTableAndDeal, joinInNewPage } from "./helpers";

// Deal me out: a guest sits out from the next deal on and the AI plays
// their seat for them; they deal back in for the hand after. Nobody moves;
// the (2s, in e2e) turn clock plays the hands out.

test("a guest deals out, the AI plays for them, and they come back", async ({
  browser,
  page,
}) => {
  await createTableAndDeal(page, "Host", "e2e-deal-out");
  const tableId = page.url().split("/table/")[1];
  // At five the scores say nothing of the deal: the dealer button shows it.
  // And alone at the table there is nobody to sit out for.
  const hostDealOut = page.getByRole("button", { name: "Deal me out" });
  await expect(page.getByText(/^Running Scores/)).toBeVisible();
  await expect(hostDealOut).toHaveCount(0);
  await expect(page.getByText("Dealing", { exact: true })).toHaveCount(0);
  await expect(page.getByText(/^Next to deal/)).toHaveCount(0);
  const guest = await joinInNewPage(browser, tableId, "Guest");
  await guest.waitForURL(/\/table\//);
  await guest.getByRole("button", { name: "Take seat now" }).click();
  await expect(guest.getByText(/^Watching/)).toHaveCount(0);
  await expect(hostDealOut).toBeVisible();

  await guest.getByRole("button", { name: "Deal me out" }).click();
  await expect(guest.getByText("Sitting out next hand")).toBeVisible();

  const nextHand = page.getByRole("button", { name: "Next hand →" });
  await expect(nextHand).toBeVisible({ timeout: 100_000 });
  await nextHand.click();

  // Out of the hand: the AI plays their seat, under their name on the ring.
  await expect(guest.getByText("The AI plays your seat")).toBeVisible();
  await expect(page.getByTitle("The AI plays for Guest")).toBeVisible();
  // They still watch from their own seat: it is the nearest on the ring.
  const own = await guest.getByTitle("The AI plays for Guest").boundingBox();
  const seatLabels = await guest.getByText(/^Seat \d/).all();
  for (const label of seatLabels) {
    expect((await label.boundingBox())!.y).toBeLessThanOrEqual(own!.y + 30);
  }

  await guest.getByRole("button", { name: "Deal me back in" }).click();
  await expect(guest.getByText("You’re in next hand")).toBeVisible();

  await expect(nextHand).toBeVisible({ timeout: 100_000 });
  await nextHand.click();
  await expect(guest.getByText(/^Watching/)).toHaveCount(0);
  await expect(
    guest.getByRole("button", { name: "Deal me out" }),
  ).toBeVisible();
});
