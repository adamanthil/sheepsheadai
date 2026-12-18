import { expect, test, type Page } from "@playwright/test";
import { createTableAndDeal, pickAloneAndBury, playableCards } from "./helpers";

// The your-turn chime is off until the player turns it on, which plays it
// once. From then on it sounds each time the turn comes round to them, at
// this table and at the next one they sit at. A headless browser has no
// speakers to listen to, so the page counts each time the real Web Audio
// graph is connected to the output: once per chime.

const PHONE = {
  viewport: { width: 390, height: 664 },
  hasTouch: true,
  isMobile: true,
};

/** Counts chimes on ``page`` and collects anything it throws. */
async function listen(page: Page): Promise<Error[]> {
  const errors: Error[] = [];
  page.on("pageerror", (err) => errors.push(err));
  await page.addInitScript(() => {
    const counter = window as unknown as { __chimes: number };
    counter.__chimes = 0;
    const connect = AudioNode.prototype.connect;
    AudioNode.prototype.connect = function (
      this: AudioNode,
      ...args: unknown[]
    ) {
      if (args[0] instanceof AudioDestinationNode) counter.__chimes += 1;
      return (connect as (...a: unknown[]) => unknown).apply(this, args);
    } as typeof connect;
  });
  return errors;
}

function chimes(page: Page) {
  return page.evaluate(
    () => (window as unknown as { __chimes: number }).__chimes,
  );
}

function chimeButton(page: Page, pressed: boolean) {
  return page.getByRole("button", { name: "Chime on your turn", pressed });
}

test("turning the chime on plays it once, and the choice is kept", async ({
  page,
}) => {
  const errors = await listen(page);
  await createTableAndDeal(page, "Chime Tester", "e2e-chime", { takeSeat: 1 });

  await chimeButton(page, false).click();
  await expect(chimeButton(page, true)).toBeVisible();
  await expect.poll(() => chimes(page)).toBe(1);

  await page.reload();
  await expect(chimeButton(page, true)).toBeVisible();
  expect(errors).toEqual([]);
});

test("a new table starts from the last choice and chimes once a turn", async ({
  page,
}) => {
  const errors = await listen(page);
  await page.addInitScript(() =>
    window.localStorage.setItem("sheepshead_turn_chime", "on"),
  );
  await createTableAndDeal(page, "Chime Tester", "e2e-chime-on", {
    takeSeat: 1,
  });
  await expect(chimeButton(page, true)).toBeVisible();

  // Picking, calling and burying are one turn: no chime between them, nor
  // for arriving with the turn already yours.
  await pickAloneAndBury(page);
  expect(await chimes(page)).toBe(0);

  // Lead to the first trick; one chime when the turn comes back.
  await playableCards(page).first().click();
  await expect.poll(() => chimes(page), { timeout: 60_000 }).toBe(1);
  expect(errors).toEqual([]);
});

test("the chime stays silent while it is off", async ({ page }) => {
  await listen(page);
  await createTableAndDeal(page, "Quiet Tester", "e2e-quiet", { takeSeat: 1 });
  await expect(chimeButton(page, false)).toBeVisible();

  // Play round to the second trick: the turn has come back at least once.
  await pickAloneAndBury(page);
  await playableCards(page).first().click();
  await expect(page.getByText("Your play")).toBeHidden({ timeout: 30_000 });
  await expect(page.getByText("Your play")).toBeVisible({ timeout: 60_000 });
  expect(await chimes(page)).toBe(0);
});

test("on a phone the chime is turned on from the table menu", async ({
  browser,
}) => {
  const context = await browser.newContext(PHONE);
  const page = await context.newPage();
  await listen(page);
  await createTableAndDeal(page, "Phone Tester", "e2e-chime-phone");

  await page.getByRole("button", { name: "Table menu" }).click();
  const row = chimeButton(page, false);
  await expect(row.getByText("off", { exact: true })).toBeVisible();
  await row.click();
  await expect(
    chimeButton(page, true).getByText("on", { exact: true }),
  ).toBeVisible();
  await expect.poll(() => chimes(page)).toBe(1);
  await context.close();
});
