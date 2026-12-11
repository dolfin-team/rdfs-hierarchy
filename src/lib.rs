pub use oxrdf;

use oxrdf::{Term, TermRef};
use rustc_hash::{FxHashMap, FxHashSet};

/// Local name of an IRI or prefixed name: the text after the last `#`, `/`
/// or `:`. It is the variable a SHACL `sh:parameter` binds to: irukame
/// (emits SHACL-SPARQL) and shacl (runs it) must agree, so both call this.
/// Lives here because both crates depend on this wasm-safe, oxrdf-only crate.
pub fn local_name(iri: &str) -> &str {
  iri.rsplit(['#', '/', ':']).next().unwrap_or_default()
}

/// A DAG-based index for rdfs:subClassOf and rdfs:subPropertyOf hierarchies.
/// Replaces transitive closure rules with a compact graph + cached ancestry.
///
/// Instead of materializing O(n²) transitive triples, we store only direct
/// edges and compute ancestors/descendants on demand (cached after rebuild).
#[derive(Debug, Clone)]
pub struct SubsumptionIndex {
  /// Direct parents: child → {parent₁, parent₂, ...}
  parents: FxHashMap<Term, FxHashSet<Term>>,

  /// Cached transitive ancestors: child → {all ancestors}
  ancestors_cache: FxHashMap<Term, FxHashSet<Term>>,

  /// Cached transitive descendants: parent → {all descendants}
  descendants_cache: FxHashMap<Term, FxHashSet<Term>>,

  /// Incremented on every structural change
  generation: u64,

  /// Generation at which caches were last built
  cache_generation: u64,
}

impl SubsumptionIndex {
  // ponytail: `_label` is dead; kept so the ~42 callers (retox, shacl, mekarui)
  // need no edit. Follow-up: `new()` / `Default` plus those caller edits.
  pub fn new(_label: impl Into<String>) -> Self {
    Self {
      parents: FxHashMap::default(),
      ancestors_cache: FxHashMap::default(),
      descendants_cache: FxHashMap::default(),
      generation: 0,
      cache_generation: 0,
    }
  }

  pub fn generation(&self) -> u64 {
    self.generation
  }

  pub fn is_empty(&self) -> bool {
    self.parents.is_empty()
  }

  /// Add a direct edge: child ⊑ parent.
  /// Returns true if this was a new edge.
  pub fn add_direct(&mut self, child: TermRef, parent: TermRef) -> bool {
    if child == parent {
      return false; // reflexive — skip
    }
    let set = self.parents.entry(child.into_owned()).or_default();
    let is_new = set.insert(parent.into_owned());
    if is_new {
      self.generation += 1;
    }
    is_new
  }

  /// Rebuild the transitive closure caches. Call once per reasoning cycle.
  pub fn rebuild(&mut self) {
    if self.cache_generation == self.generation {
      return; // nothing changed
    }

    self.ancestors_cache.clear();
    self.descendants_cache.clear();

    // Collect all known nodes
    let all_nodes: Vec<Term> = {
      let mut nodes: FxHashSet<Term> = FxHashSet::default();
      for (child, parents) in &self.parents {
        nodes.insert(child.clone());
        for p in parents {
          nodes.insert(p.clone());
        }
      }
      nodes.into_iter().collect()
    };

    // Compute ancestors for every node
    for node in &all_nodes {
      let ancestors = self.compute_ancestors(node);
      self.ancestors_cache.insert(node.clone(), ancestors);
    }

    // Build reverse (descendants) index
    for (child, ancestors) in &self.ancestors_cache {
      for ancestor in ancestors {
        self
          .descendants_cache
          .entry(ancestor.clone())
          .or_default()
          .insert(child.clone());
      }
    }

    self.cache_generation = self.generation;
  }

  /// Every node reachable through `parents`, by one iterative search per node:
  /// complete on cycles (a memoized DFS cuts a cycle short at its first node).
  // ponytail: O(nodes × edges); condense SCCs first if hierarchies grow large.
  fn compute_ancestors(&self, node: &Term) -> FxHashSet<Term> {
    let mut seen = FxHashSet::default();
    let mut stack = vec![node.clone()];
    while let Some(n) = stack.pop() {
      for p in self.parents.get(&n).into_iter().flatten() {
        if seen.insert(p.clone()) {
          stack.push(p.clone());
        }
      }
    }
    seen
  }

  /// Is `child` a (transitive) sub of `parent`?
  /// Must call rebuild() first.
  pub fn is_sub_of(&self, child: &Term, parent: &Term) -> bool {
    if child == parent {
      return true; // reflexive
    }
    self
      .ancestors_cache
      .get(child)
      .map_or(false, |anc| anc.contains(parent))
  }

  /// Every node with a direct parent (the children of the index).
  pub fn children(&self) -> impl Iterator<Item = &Term> {
    self.parents.keys()
  }

  /// Get all ancestors of `node` (not including self).
  pub fn ancestors(&self, node: &Term) -> Option<&FxHashSet<Term>> {
    self.ancestors_cache.get(node)
  }

  /// Get all descendants of `node` (not including self).
  pub fn descendants(&self, node: &Term) -> Option<&FxHashSet<Term>> {
    self.descendants_cache.get(node)
  }

  /// Get direct parents only.
  pub fn direct_parents(&self, node: &Term) -> Option<&FxHashSet<Term>> {
    self.parents.get(node)
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use oxrdf::NamedNode;

  fn term(iri: &str) -> Term {
    Term::NamedNode(NamedNode::new_unchecked(iri))
  }

  #[test]
  fn local_name_splits_on_hash_slash_colon() {
    assert_eq!(local_name("http://ex.org/ns#foo"), "foo");
    assert_eq!(local_name("http://ex.org/ns/bar"), "bar");
    assert_eq!(local_name("ex:baz"), "baz");
    assert_eq!(local_name("noSep"), "noSep");
    // pin current edge behaviour
    assert_eq!(local_name("http://ex.org/ns#"), "");
    assert_eq!(local_name(""), "");
  }

  #[test]
  fn test_linear_chain() {
    let mut idx = SubsumptionIndex::new("subClassOf");
    let a = term("http://ex.org/A");
    let b = term("http://ex.org/B");
    let c = term("http://ex.org/C");
    let d = term("http://ex.org/D");

    idx.add_direct(a.as_ref(), b.as_ref());
    idx.add_direct(b.as_ref(), c.as_ref());
    idx.add_direct(c.as_ref(), d.as_ref());
    idx.rebuild();

    assert!(idx.is_sub_of(&a, &b));
    assert!(idx.is_sub_of(&a, &c));
    assert!(idx.is_sub_of(&a, &d));
    assert!(idx.is_sub_of(&b, &d));
    assert!(!idx.is_sub_of(&d, &a));
  }

  #[test]
  fn test_diamond() {
    let mut idx = SubsumptionIndex::new("subClassOf");
    let a = term("http://ex.org/A");
    let b = term("http://ex.org/B");
    let c = term("http://ex.org/C");
    let d = term("http://ex.org/D");

    idx.add_direct(d.as_ref(), b.as_ref());
    idx.add_direct(d.as_ref(), c.as_ref());
    idx.add_direct(b.as_ref(), a.as_ref());
    idx.add_direct(c.as_ref(), a.as_ref());
    idx.rebuild();

    assert!(idx.is_sub_of(&d, &a));
    assert!(idx.is_sub_of(&d, &b));
    assert!(idx.is_sub_of(&d, &c));
    assert!(!idx.is_sub_of(&a, &d));
  }

  #[test]
  fn test_reflexive_ignored() {
    let mut idx = SubsumptionIndex::new("subClassOf");
    let a = term("http://ex.org/A");
    assert!(!idx.add_direct(a.as_ref(), a.as_ref()));
    assert!(idx.is_sub_of(&a, &a));
  }

  #[test]
  fn test_long_chain() {
    let mut idx = SubsumptionIndex::new("subClassOf");
    let classes: Vec<Term> = (0..60)
      .map(|i| term(&format!("http://ex.org/C{}", i)))
      .collect();

    for i in 0..59 {
      idx.add_direct(classes[i].as_ref(), classes[i + 1].as_ref());
    }
    idx.rebuild();

    assert!(idx.is_sub_of(&classes[0], &classes[59]));
    let anc = idx.ancestors(&classes[0]).unwrap();
    assert_eq!(anc.len(), 59);
  }

  #[test]
  fn test_descendants() {
    let mut idx = SubsumptionIndex::new("subClassOf");
    let a = term("http://ex.org/A");
    let b = term("http://ex.org/B");
    let c = term("http://ex.org/C");
    idx.add_direct(b.as_ref(), a.as_ref());
    idx.add_direct(c.as_ref(), a.as_ref());
    idx.rebuild();

    let desc = idx.descendants(&a).unwrap();
    assert!(desc.contains(&b));
    assert!(desc.contains(&c));
    assert_eq!(desc.len(), 2);
  }

  #[test]
  fn test_rebuild_idempotent() {
    let mut idx = SubsumptionIndex::new("subClassOf");
    let a = term("http://ex.org/A");
    let b = term("http://ex.org/B");
    idx.add_direct(a.as_ref(), b.as_ref());
    idx.rebuild();
    let gener = idx.generation();
    idx.rebuild();
    assert_eq!(idx.generation(), gener);
  }

  #[test]
  fn test_is_empty_tracks_edges() {
    let mut idx = SubsumptionIndex::new("subClassOf");
    assert!(idx.is_empty());
    let a = term("http://ex.org/A");
    idx.add_direct(a.as_ref(), a.as_ref()); // reflexive: ignored
    assert!(idx.is_empty());
    let b = term("http://ex.org/B");
    idx.add_direct(a.as_ref(), b.as_ref());
    assert!(!idx.is_empty());
  }

  #[test]
  fn test_rebuild_picks_up_edge_added_after_rebuild() {
    // covers the inlined cache_generation == generation check
    let mut idx = SubsumptionIndex::new("subClassOf");
    let a = term("http://ex.org/A");
    let b = term("http://ex.org/B");
    let c = term("http://ex.org/C");
    idx.add_direct(a.as_ref(), b.as_ref());
    idx.rebuild();
    assert!(!idx.is_sub_of(&a, &c));
    idx.add_direct(b.as_ref(), c.as_ref());
    idx.rebuild();
    assert!(idx.is_sub_of(&a, &c));
    assert!(idx.descendants(&c).unwrap().contains(&a));
  }

  #[test]
  fn test_cycle_closure_complete() {
    // a ⊑ b ⊑ c ⊑ a: every node sees the other two, whatever the hash order.
    let names = ["http://ex.org/A", "http://ex.org/B", "http://ex.org/C"];
    let n: Vec<Term> = names.iter().map(|s| term(s)).collect();
    let mut idx = SubsumptionIndex::new("subClassOf");
    for i in 0..3 {
      idx.add_direct(n[i].as_ref(), n[(i + 1) % 3].as_ref());
    }
    idx.rebuild();
    for x in &n {
      for y in n.iter().filter(|y| *y != x) {
        assert!(
          idx.ancestors(x).is_some_and(|a| a.contains(y)),
          "{x} missing ancestor {y}"
        );
        assert!(
          idx.descendants(x).is_some_and(|d| d.contains(y)),
          "{x} missing descendant {y}"
        );
      }
    }
  }

  #[test]
  fn test_equivalence_two_cycle() {
    // C ≡ D as C ⊑ D ⊑ C, then D ⊑ E.
    let (c, d, e) = (term("http://ex.org/C"), term("http://ex.org/D"), term("http://ex.org/E"));
    let mut idx = SubsumptionIndex::new("subClassOf");
    idx.add_direct(c.as_ref(), d.as_ref());
    idx.add_direct(d.as_ref(), c.as_ref());
    idx.rebuild();
    for (x, y) in [(&c, &d), (&d, &c)] {
      assert!(idx.ancestors(x).is_some_and(|a| a.contains(y)), "{x} missing ancestor {y}");
      assert!(idx.descendants(x).is_some_and(|a| a.contains(y)), "{x} missing descendant {y}");
      assert!(idx.is_sub_of(x, y));
    }
    idx.add_direct(d.as_ref(), e.as_ref());
    idx.rebuild();
    assert!(idx.ancestors(&c).is_some_and(|a| a.contains(&e)));
    assert!(idx.descendants(&e).is_some_and(|a| a.contains(&c) && a.contains(&d)));
  }
}
