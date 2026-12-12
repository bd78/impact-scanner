//! Group-size statistics. All physical values are in millimetres internally.

/// Millimetres per display unit ("mm", "cm", "inch"); unknown units count as mm.
pub fn mm_per_unit(unit: &str) -> f64 {
    match unit {
        "cm" => 10.0,
        "inch" => 25.4,
        _ => 1.0,
    }
}

pub fn to_unit(mm: f64, unit: &str) -> f64 {
    mm / mm_per_unit(unit)
}

pub fn from_unit(value: f64, unit: &str) -> f64 {
    value * mm_per_unit(unit)
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct GroupStats {
    pub n: usize,
    /// horizontal extent, centre to centre
    pub width_mm: f64,
    /// vertical extent, centre to centre
    pub height_mm: f64,
    /// extreme spread: largest centre-to-centre distance
    pub diameter_mm: f64,
    pub center_x_px: f64,
    pub center_y_px: f64,
}

/// `points_px`: shot centres in pixels. `px_per_mm`: scale (> 0).
pub fn group_stats(points_px: &[(f64, f64)], px_per_mm: f64) -> Option<GroupStats> {
    if points_px.is_empty() || px_per_mm <= 0.0 || px_per_mm.is_nan() {
        return None;
    }
    let n = points_px.len();
    let (mut x0, mut x1, mut y0, mut y1) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
    let (mut sx, mut sy) = (0.0, 0.0);
    for &(x, y) in points_px {
        x0 = x0.min(x);
        x1 = x1.max(x);
        y0 = y0.min(y);
        y1 = y1.max(y);
        sx += x;
        sy += y;
    }
    let mut diameter: f64 = 0.0;
    for (i, a) in points_px.iter().enumerate() {
        for b in &points_px[i + 1..] {
            diameter = diameter.max((a.0 - b.0).hypot(a.1 - b.1));
        }
    }
    Some(GroupStats {
        n,
        width_mm: (x1 - x0) / px_per_mm,
        height_mm: (y1 - y0) / px_per_mm,
        diameter_mm: diameter / px_per_mm,
        center_x_px: sx / n as f64,
        center_y_px: sy / n as f64,
    })
}

/// q-th percentile (0-100) with linear interpolation between ranks (NumPy default).
pub fn percentile(values: &[f64], q: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut v = values.to_vec();
    v.sort_by(f64::total_cmp);
    let pos = (v.len() - 1) as f64 * q / 100.0;
    let lo = pos as usize;
    let hi = (lo + 1).min(v.len() - 1);
    v[lo] + (v[hi] - v[lo]) * (pos - lo as f64)
}

/// Mean and sample standard deviation (ddof = 1). Std is 0 for a single value.
pub fn mean_std(values: &[f64]) -> (f64, f64) {
    let n = values.len();
    if n == 0 {
        return (0.0, 0.0);
    }
    let m = values.iter().sum::<f64>() / n as f64;
    if n < 2 {
        return (m, 0.0);
    }
    let var = values.iter().map(|v| (v - m).powi(2)).sum::<f64>() / (n - 1) as f64;
    (m, var.sqrt())
}

/// Statistics over several groups: (mean, sample std) per metric.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Summary {
    pub width_mm: (f64, f64),
    pub height_mm: (f64, f64),
    pub diameter_mm: (f64, f64),
    pub n_shots: (f64, f64),
    /// number of groups
    pub count: usize,
    pub total_shots: usize,
    /// 90 % of the groups are at or below
    pub diameter_p90_mm: f64,
}

/// The one aggregation used at every level (photo, selection of records).
/// Groups are pooled, never weighted by photo. Empty input gives zeros.
pub fn summarize_groups(groups: &[GroupStats]) -> Summary {
    let col = |f: fn(&GroupStats) -> f64| groups.iter().map(f).collect::<Vec<_>>();
    let diameters = col(|g| g.diameter_mm);
    Summary {
        width_mm: mean_std(&col(|g| g.width_mm)),
        height_mm: mean_std(&col(|g| g.height_mm)),
        diameter_mm: mean_std(&diameters),
        n_shots: mean_std(&col(|g| g.n as f64)),
        count: groups.len(),
        total_shots: groups.iter().map(|g| g.n).sum(),
        diameter_p90_mm: percentile(&diameters, 90.0),
    }
}

/// Single-linkage clustering: two points are in the same cluster when a chain of
/// points at most `max_dist` apart joins them. Returns one cluster index per point;
/// clusters are numbered in reading order (row bands of `max_dist`, then x).
pub fn cluster_points(points: &[(f64, f64)], max_dist: f64) -> Vec<usize> {
    let n = points.len();
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    for i in 0..n {
        for j in i + 1..n {
            if (points[i].0 - points[j].0).hypot(points[i].1 - points[j].1) <= max_dist {
                let (ri, rj) = (find(&mut parent, i), find(&mut parent, j));
                parent[ri] = rj;
            }
        }
    }
    let roots: Vec<usize> = (0..n).map(|i| find(&mut parent, i)).collect();
    // (root, row band, mean x) per cluster, in first-seen order like a Python dict
    let mut clusters: Vec<(usize, Vec<usize>)> = Vec::new();
    for (i, &r) in roots.iter().enumerate() {
        match clusters.iter_mut().find(|c| c.0 == r) {
            Some(c) => c.1.push(i),
            None => clusters.push((r, vec![i])),
        }
    }
    let band = max_dist.max(1e-9);
    let mut keyed: Vec<(f64, f64, usize)> = clusters
        .iter()
        .map(|(r, m)| {
            let k = m.len() as f64;
            let cy = m.iter().map(|&i| points[i].1).sum::<f64>() / k;
            let cx = m.iter().map(|&i| points[i].0).sum::<f64>() / k;
            ((cy / band).round_ties_even(), cx, *r)
        })
        .collect();
    keyed.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    roots
        .iter()
        .map(|r| keyed.iter().position(|k| k.2 == *r).unwrap_or(0))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stats_of_a_square() {
        let s = group_stats(&[(0.0, 0.0), (10.0, 0.0), (0.0, 10.0), (10.0, 10.0)], 2.0);
        let s = s.unwrap_or_default();
        assert_eq!((s.n, s.width_mm, s.height_mm), (4, 5.0, 5.0));
        assert!((s.diameter_mm - 50f64.sqrt()).abs() < 1e-12);
        assert_eq!((s.center_x_px, s.center_y_px), (5.0, 5.0));
        assert!(group_stats(&[], 1.0).is_none());
        assert!(group_stats(&[(1.0, 1.0)], 0.0).is_none());
    }

    #[test]
    fn percentile_and_std_match_numpy() {
        assert_eq!(percentile(&[1.0, 2.0, 3.0, 4.0], 90.0), 3.7);
        let (m, s) = mean_std(&[2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]);
        assert_eq!(m, 5.0);
        assert!((s - 2.138089935299395).abs() < 1e-12);
        assert_eq!(mean_std(&[3.0]), (3.0, 0.0));
    }

    #[test]
    fn summary_pools_groups() {
        let g = |n, d| GroupStats {
            n,
            diameter_mm: d,
            ..Default::default()
        };
        let s = summarize_groups(&[g(3, 10.0), g(5, 20.0)]);
        assert_eq!(
            (s.count, s.total_shots, s.diameter_mm.0, s.n_shots.0),
            (2, 8, 15.0, 4.0)
        );
        assert_eq!(summarize_groups(&[]), Summary::default());
    }

    #[test]
    fn clusters_in_reading_order() {
        // two rows: right cluster on top row, left cluster on the bottom row, then top-left
        let pts = [(100.0, 0.0), (101.0, 1.0), (0.0, 100.0), (0.0, 0.0)];
        assert_eq!(cluster_points(&pts, 5.0), vec![1, 1, 2, 0]);
    }
}
