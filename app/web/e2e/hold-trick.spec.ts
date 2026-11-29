import { expect, test, type Page } from "@playwright/test";
import { createTableAndDeal, pickAloneAndBury, playableCards } from "./helpers";

// Holding a finger on the table keeps a taken trick there past its usual
// look (2s, then a 1.3s collect) until the finger lifts; play carries on
// underneath. Without the hold, the table would show the next trick — with
// fewer than five cards on it — within a few seconds of the trick ending.

/** How many seats show a played card on the table. */
function cardsOnTable(page: Page) {
  return page
    .locator("[data-seat-rel]")
    .filter({ hasText: /[♠♣♥♦]/ })
    .count();
}

test("holding the table delays the trick's collect until release", async ({
  page,
}) => {
  await createTableAndDeal(page, "Hold Tester", "e2e-hold", { takeSeat: 1 });
  await pickAloneAndBury(page);

  // Put a finger on the table (a touch pointer, so the mouse stays free to
  // play a card), then lead; the AIs finish the trick.
  await page.getByText(/^Trick 1 of 6$/).dispatchEvent("pointerdown", {
    pointerId: 7,
    pointerType: "touch",
    button: 0,
    isPrimary: true,
  });
  await playableCards(page).first().click();
  await expect.poll(() => cardsOnTable(page), { timeout: 15_000 }).toBe(5);

  // Well past the look and the collect, a whole trick is still on the
  // table: the first one, or a later one also taken while held.
  const heldUntil = Date.now() + 6_000;
  while (Date.now() < heldUntil) {
    expect(await cardsOnTable(page)).toBe(5);
    await page.waitForTimeout(250);
  }

  await page.evaluate(() =>
    window.dispatchEvent(
      new PointerEvent("pointerup", { pointerId: 7, pointerType: "touch" }),
    ),
  );
  await expect
    .poll(() => cardsOnTable(page), { timeout: 5_000 })
    .toBeLessThan(5);
});
