# train split

任务数：**80**；场景数：**33**。

## Distribution

| Planning category | Simple | Moderate | Complex | Total |
|---|---:|---:|---:|---:|
| `PnP` | 31 | 10 | 0 | 41 |
| `PnP_long_terms` | 12 | 14 | 11 | 37 |
| `human_skill` | 0 | 2 | 0 | 2 |

## Tasks

| # | Task | Planning | Difficulty | Scene |
|---:|---|---|---|---|
| 1 | `AnimalsInBinTask` | `PnP_long_terms` | `simple` | `toys_cleanup.usda` |
| 2 | `AppleAndYogurtInBowlTask` | `PnP_long_terms` | `moderate` | `workdesk_snacks.usda` |
| 3 | `BBQSauceInBinTask` | `PnP_long_terms` | `simple` | `bin_condiments.usda` |
| 4 | `BagelsOnPlateTask` | `PnP_long_terms` | `simple` | `bagel_plate_banana_bowl.usda` |
| 5 | `BananaOnPlateTask` | `PnP` | `simple` | `bagel_plate_banana_bowl.usda` |
| 6 | `BananaThenRubiksCubeTask` | `PnP_long_terms` | `simple` | `rubiks_cube_banana_bowl.usda` |
| 7 | `BananasInBinOneMoreTask` | `PnP` | `moderate` | `bananas_5_grey_bin.usda` |
| 8 | `BananasInBinThreeTotalTask` | `PnP` | `moderate` | `bananas_5_grey_bin.usda` |
| 9 | `BananasInCrateTask` | `PnP` | `moderate` | `bananas_5_in_crate.usda` |
| 10 | `BananasOutOfBinTask` | `PnP_long_terms` | `moderate` | `bananas_5_grey_bin.usda` |
| 11 | `BlockStackingOrderAgnosticTask` | `PnP_long_terms` | `complex` | `colored_blocks.usda` |
| 12 | `BlockStackingSpecifiedOrderTask` | `PnP_long_terms` | `complex` | `colored_blocks.usda` |
| 13 | `BlocksInBinTask` | `PnP_long_terms` | `complex` | `toys_cleanup.usda` |
| 14 | `BowlStackingLeftOnRightTask` | `PnP` | `simple` | `bowls_2_table.usda` |
| 15 | `BowlStackingRightOnLeftTask` | `PnP` | `simple` | `bowls_2_table.usda` |
| 16 | `ButterAboveRaisinTask` | `PnP` | `simple` | `butter_raisin_box.usda` |
| 17 | `CannedFoodInBinTask` | `PnP` | `simple` | `bin_condiments.usda` |
| 18 | `ClampInRightBinTask` | `PnP` | `simple` | `tools_container.usda` |
| 19 | `CleanUpToysTask` | `PnP_long_terms` | `complex` | `toys_cleanup.usda` |
| 20 | `CoffeePotInBinTask` | `PnP` | `simple` | `bin_condiments.usda` |
| 21 | `CondimentsInBinTask` | `PnP_long_terms` | `complex` | `bin_condiments.usda` |
| 22 | `CookingClearPlateTask` | `PnP_long_terms` | `moderate` | `cooking_table.usda` |
| 23 | `CookingPickPastaToolTask` | `PnP` | `simple` | `cooking_table.usda` |
| 24 | `CubesAndBlocksInBinTask` | `PnP_long_terms` | `complex` | `toys_cleanup.usda` |
| 25 | `DishesInBinTask` | `PnP_long_terms` | `moderate` | `mugs2_bananas2_ketchup_rubiks3_bin.usda` |
| 26 | `FoodPacking1BoxesTask` | `PnP` | `simple` | `foodpacking_1bin_1box_1can.usda` |
| 27 | `FoodPacking1CansTask` | `PnP` | `simple` | `foodpacking_1bin_1box_1can.usda` |
| 28 | `FoodPackingByColorTask` | `PnP_long_terms` | `moderate` | `food_packing.usda` |
| 29 | `GrabABagelTask` | `PnP` | `simple` | `breakfast_table.usda` |
| 30 | `GrabAFruitTask` | `PnP` | `simple` | `breakfast_table.usda` |
| 31 | `GreenSpoonsInPotTask` | `PnP_long_terms` | `complex` | `ladle_pot.usda` |
| 32 | `HammersInLeftBinTask` | `PnP_long_terms` | `moderate` | `tools_container.usda` |
| 33 | `JugsOnShelfTask` | `PnP_long_terms` | `simple` | `shelf_with_cleaning_products.usda` |
| 34 | `LargerObjectRaisinBoxInBinTask` | `PnP` | `simple` | `butter_raisin_box_grey_bin.usda` |
| 35 | `MarkerInMugTask` | `PnP` | `moderate` | `workdesk.usda` |
| 36 | `MouseOnKeyboardTask` | `PnP` | `simple` | `workdesk.usda` |
| 37 | `MoveBananaToBagelPlateTask` | `PnP_long_terms` | `simple` | `breakfast_table.usda` |
| 38 | `MustardAboveRaisinTask` | `PnP` | `simple` | `mustard_raisin_box.usda` |
| 39 | `MustardInLeftBinTask` | `PnP` | `simple` | `two_bin.usda` |
| 40 | `MustardInRightBinTask` | `PnP` | `simple` | `two_bin.usda` |
| 41 | `NonHammerToolsInRightBinTask` | `PnP_long_terms` | `moderate` | `tools_container.usda` |
| 42 | `OneBottleInSquarePailTask` | `PnP` | `simple` | `shelf_with_cleaning_products.usda` |
| 43 | `OneBottleOnShelfTask` | `PnP` | `simple` | `shelf_with_cleaning_products.usda` |
| 44 | `PickGlassesTask` | `PnP` | `simple` | `workdesk.usda` |
| 45 | `PickOrangeObjectTask` | `PnP` | `simple` | `cooking_table.usda` |
| 46 | `PickUpGreenObjectTask` | `PnP` | `simple` | `green.usda` |
| 47 | `PinkSpoonInPotTask` | `PnP` | `moderate` | `ladle_pot.usda` |
| 48 | `PlasticBottlesInSquarePailTask` | `PnP_long_terms` | `complex` | `shelf_with_cleaning_products.usda` |
| 49 | `RecycleCartonsOnBoxTask` | `PnP_long_terms` | `simple` | `cartons_on_box.usda` |
| 50 | `RecycleCartonsVerticalCrateTask` | `PnP_long_terms` | `moderate` | `cartons_in_vertical_crate.usda` |
| 51 | `ReorientJugTask` | `human_skill` | `moderate` | `shelf_with_cleaning_products.usda` |
| 52 | `ReorientWhiteMugsTask` | `human_skill` | `moderate` | `mugs4_measuringcup_drill_bowl_v2.usda` |
| 53 | `RubiksCubeAndBananaTask` | `PnP_long_terms` | `simple` | `rubiks_cube_banana_bowl.usda` |
| 54 | `RubiksCubeBehindBowlTask` | `PnP` | `moderate` | `rubiks_cube_banana_bowl.usda` |
| 55 | `RubiksCubeInFrontOfBowlTask` | `PnP` | `moderate` | `rubiks_cube_banana_bowl.usda` |
| 56 | `RubiksCubeLeftOfBowlTask` | `PnP` | `moderate` | `rubiks_cube_banana_bowl.usda` |
| 57 | `RubiksCubeOrBananaTask` | `PnP` | `simple` | `rubiks_cube_banana_bowl.usda` |
| 58 | `RubiksCubeTask` | `PnP` | `simple` | `rubiks_cube_bowl.usda` |
| 59 | `RubiksCubeThenBananaTask` | `PnP_long_terms` | `simple` | `rubiks_cube_banana_bowl.usda` |
| 60 | `RubiksCubesInBinTask` | `PnP_long_terms` | `complex` | `toys_cleanup.usda` |
| 61 | `SauceBottlesCrateTask` | `PnP` | `simple` | `bottles_crate.usda` |
| 62 | `SmallerObjectButterInBinTask` | `PnP` | `simple` | `butter_raisin_box_grey_bin.usda` |
| 63 | `SpoonsInPotTask` | `PnP_long_terms` | `complex` | `ladle_pot.usda` |
| 64 | `Stack3RubiksCubeTask` | `PnP_long_terms` | `moderate` | `rubiks_cube_3.usda` |
| 65 | `StackYellowOnRedTask` | `PnP` | `moderate` | `toys_cleanup.usda` |
| 66 | `TakeMeasuringSpoonOutTask` | `PnP` | `simple` | `mugs4_measuringcup_drill_bowl_v2.usda` |
| 67 | `TakeMugsOffOfShelfTask` | `PnP_long_terms` | `moderate` | `mugs_on_shelf.usda` |
| 68 | `ThrowAwayAppleTask` | `PnP` | `simple` | `workdesk_snacks.usda` |
| 69 | `ThrowAwaySnacksTask` | `PnP_long_terms` | `simple` | `workdesk_snacks.usda` |
| 70 | `ToolOrganizationBothTask` | `PnP_long_terms` | `moderate` | `tools_container.usda` |
| 71 | `ToolOrganizationTask` | `PnP_long_terms` | `moderate` | `tools_container.usda` |
| 72 | `ToolsPickingAllHammersTask` | `PnP_long_terms` | `complex` | `tools_picking.usda` |
| 73 | `ToolsPickingDrillTask` | `PnP` | `simple` | `tools_picking.usda` |
| 74 | `ToolsPickingHammerTask` | `PnP` | `simple` | `tools_picking.usda` |
| 75 | `UnstackRubiksCubeTask` | `PnP_long_terms` | `moderate` | `mug_banana_ketchup_bowl_rubiks3_bin.usda` |
| 76 | `UtensilsInMugTask` | `PnP_long_terms` | `moderate` | `breakfast_table.usda` |
| 77 | `WhiteMugInCenterOfTableTask` | `PnP` | `moderate` | `objects_around_table.usda` |
| 78 | `WhiteMugsInBinTask` | `PnP_long_terms` | `simple` | `mugs2_bananas2_ketchup_rubiks3_bin.usda` |
| 79 | `YellowAndWhiteObjectsInBinTask` | `PnP_long_terms` | `simple` | `mug_banana_ketchup_bowl_rubiks3_bin.usda` |
| 80 | `YogurtInBowlTask` | `PnP` | `simple` | `breakfast_table.usda` |
