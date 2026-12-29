use super::*;

#[test]
fn the_report_groups_equal_exposures() {
    assert_eq!(describe(&[2.0, 1.0, 1.01, 12.5]), "2 at 1x, 1 at 2x, 1 at 12.5x");
}
