# Copyright 2026 Moore Threads
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Qt-independent semantic model for the LambdaEngine top menu bar."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum
import re
from types import MappingProxyType
from typing import TypeAlias


_IDENTIFIER_PATTERN = re.compile(
    r"^[a-z][a-z0-9]*(?:[._-][a-z0-9]+)*$",
)


def _validate_identifier(value: str, field_name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a string")
    if not _IDENTIFIER_PATTERN.fullmatch(value):
        raise ValueError(
            f"{field_name} must be a stable lowercase identifier: {value!r}",
        )
    return value


def _validate_text(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value


def _validate_bool(value: bool, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{field_name} must be bool")
    return value


class MenuItemKind(Enum):
    """The three kinds of child nodes supported by the semantic menu tree."""

    ACTION = "action"
    SUBMENU = "submenu"
    SEPARATOR = "separator"


class PlacementKind(Enum):
    """Insertion modes accepted by :class:`MenuPlacement`."""

    APPEND = "append"
    BEFORE = "before"
    AFTER = "after"


@dataclass(frozen=True, slots=True)
class MenuActionContext:
    """Qt-independent context passed to a menu Action handler."""

    active_pane_id: str | None = None
    selected_object_id: str | None = None
    selected_light_id: str | None = None
    values: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.values, Mapping):
            raise TypeError("values must be a mapping")
        object.__setattr__(
            self,
            "values",
            MappingProxyType(dict(self.values)),
        )


MenuActionHandler: TypeAlias = Callable[[MenuActionContext], object]


class MenuAction:
    """An executable, Qt-independent menu node."""

    __slots__ = (
        "_item_id",
        "_title",
        "_owner_id",
        "_command_id",
        "_handler",
        "_shortcut",
        "_checkable",
        "_checked",
        "_enabled",
        "_visible",
    )

    def __init__(
        self,
        item_id: str,
        title: str,
        *,
        owner_id: str,
        command_id: str,
        handler: MenuActionHandler,
        shortcut: str | None = None,
        checkable: bool = False,
        checked: bool = False,
        enabled: bool = True,
        visible: bool = True,
    ) -> None:
        self._item_id = _validate_identifier(item_id, "item_id")
        self._title = _validate_text(title, "title")
        self._owner_id = _validate_identifier(owner_id, "owner_id")
        self._command_id = _validate_identifier(command_id, "command_id")
        if not callable(handler):
            raise TypeError("handler must be callable")
        self._handler = handler
        if shortcut is not None:
            shortcut = _validate_text(shortcut, "shortcut")
        self._shortcut = shortcut
        self._checkable = _validate_bool(checkable, "checkable")
        self._checked = _validate_bool(checked, "checked")
        if self._checked and not self._checkable:
            raise ValueError("checked must be False for a non-checkable Action")
        self._enabled = _validate_bool(enabled, "enabled")
        self._visible = _validate_bool(visible, "visible")

    @property
    def item_id(self) -> str:
        return self._item_id

    @property
    def title(self) -> str:
        return self._title

    @property
    def owner_id(self) -> str:
        return self._owner_id

    @property
    def command_id(self) -> str:
        return self._command_id

    @property
    def handler(self) -> MenuActionHandler:
        return self._handler

    @property
    def shortcut(self) -> str | None:
        return self._shortcut

    @property
    def checkable(self) -> bool:
        return self._checkable

    @property
    def checked(self) -> bool:
        return self._checked

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def visible(self) -> bool:
        return self._visible

    def _with_state(
        self,
        *,
        enabled: bool,
        visible: bool,
        checked: bool,
    ) -> "MenuAction":
        return MenuAction(
            self.item_id,
            self.title,
            owner_id=self.owner_id,
            command_id=self.command_id,
            handler=self.handler,
            shortcut=self.shortcut,
            checkable=self.checkable,
            checked=checked,
            enabled=enabled,
            visible=visible,
        )


class MenuPlacement:
    """Stable insertion position for a menu or menu-item sequence."""

    __slots__ = ("_kind", "_anchor_id")

    def __init__(self, kind: PlacementKind, anchor_id: str | None = None) -> None:
        if not isinstance(kind, PlacementKind):
            raise TypeError("kind must be a PlacementKind")
        if kind is PlacementKind.APPEND:
            if anchor_id is not None:
                raise ValueError("append placement cannot have an anchor")
        else:
            if anchor_id is None:
                raise ValueError("before/after placement requires an anchor")
            anchor_id = _validate_identifier(anchor_id, "anchor_id")
        self._kind = kind
        self._anchor_id = anchor_id

    @classmethod
    def append(cls) -> "MenuPlacement":
        return cls(PlacementKind.APPEND)

    @classmethod
    def before(cls, anchor_id: str) -> "MenuPlacement":
        return cls(PlacementKind.BEFORE, anchor_id)

    @classmethod
    def after(cls, anchor_id: str) -> "MenuPlacement":
        return cls(PlacementKind.AFTER, anchor_id)

    @property
    def kind(self) -> PlacementKind:
        return self._kind

    @property
    def anchor_id(self) -> str | None:
        return self._anchor_id


class TopMenu:
    """An ordered top-level menu such as File, Edit or Render."""

    __slots__ = (
        "_menu_id",
        "_title",
        "_owner_id",
        "_items",
        "_enabled",
        "_visible",
    )

    def __init__(
        self,
        menu_id: str,
        title: str,
        *,
        owner_id: str,
        items: tuple["MenuItem", ...] = (),
        enabled: bool = True,
        visible: bool = True,
    ) -> None:
        self._menu_id = _validate_identifier(menu_id, "menu_id")
        self._title = _validate_text(title, "title")
        self._owner_id = _validate_identifier(owner_id, "owner_id")
        self._items = _validate_child_items(items, "items")
        self._enabled = _validate_bool(enabled, "enabled")
        self._visible = _validate_bool(visible, "visible")

    @property
    def menu_id(self) -> str:
        return self._menu_id

    @property
    def title(self) -> str:
        return self._title

    @property
    def owner_id(self) -> str:
        return self._owner_id

    @property
    def items(self) -> tuple["MenuItem", ...]:
        return self._items

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def visible(self) -> bool:
        return self._visible

    def _with_items(self, items: tuple["MenuItem", ...]) -> "TopMenu":
        return TopMenu(
            self.menu_id,
            self.title,
            owner_id=self.owner_id,
            items=items,
            enabled=self.enabled,
            visible=self.visible,
        )


class Submenu:
    """An ordered nested menu node."""

    __slots__ = ("_menu_id", "_title", "_owner_id", "_items")

    def __init__(
        self,
        menu_id: str,
        title: str,
        *,
        owner_id: str,
        items: tuple["MenuItem", ...] = (),
    ) -> None:
        self._menu_id = _validate_identifier(menu_id, "menu_id")
        self._title = _validate_text(title, "title")
        self._owner_id = _validate_identifier(owner_id, "owner_id")
        self._items = _validate_child_items(items, "items")

    @property
    def menu_id(self) -> str:
        return self._menu_id

    @property
    def title(self) -> str:
        return self._title

    @property
    def owner_id(self) -> str:
        return self._owner_id

    @property
    def items(self) -> tuple["MenuItem", ...]:
        return self._items

    def _with_items(self, items: tuple["MenuItem", ...]) -> "Submenu":
        return Submenu(
            self.menu_id,
            self.title,
            owner_id=self.owner_id,
            items=items,
        )


class MenuItem:
    """One Action, submenu, separator, or top-menu contribution entry."""

    __slots__ = (
        "_kind",
        "_action",
        "_submenu",
        "_top_menu",
        "_item_id",
        "_owner_id",
    )

    def __init__(
        self,
        *,
        kind: MenuItemKind,
        action: MenuAction | None = None,
        submenu: Submenu | None = None,
        top_menu: TopMenu | None = None,
        item_id: str | None = None,
        owner_id: str | None = None,
    ) -> None:
        if not isinstance(kind, MenuItemKind):
            raise TypeError("kind must be a MenuItemKind")
        payload_count = sum(
            value is not None
            for value in (action, submenu, top_menu, item_id)
        )
        if kind is MenuItemKind.ACTION:
            if not isinstance(action, MenuAction) or payload_count != 1:
                raise ValueError("ACTION requires exactly one MenuAction")
            item_id = action.item_id
            owner_id = action.owner_id
        elif kind is MenuItemKind.SUBMENU:
            if submenu is not None and top_menu is not None:
                raise ValueError("a MenuItem cannot contain two menus")
            if submenu is None and top_menu is None:
                raise ValueError("SUBMENU requires a Submenu or TopMenu")
            if item_id is not None:
                raise ValueError("SUBMENU cannot define item_id")
            menu = submenu if submenu is not None else top_menu
            owner_id = menu.owner_id
        else:
            if action is not None or submenu is not None or top_menu is not None:
                raise ValueError("SEPARATOR cannot contain another node")
            if item_id is None or owner_id is None:
                raise ValueError("SEPARATOR requires item_id and owner_id")
            item_id = _validate_identifier(item_id, "item_id")
            owner_id = _validate_identifier(owner_id, "owner_id")
            payload_count = 1
        self._kind = kind
        self._action = action
        self._submenu = submenu
        self._top_menu = top_menu
        self._item_id = item_id
        self._owner_id = owner_id

    @classmethod
    def action(cls, action: MenuAction) -> "MenuItem":
        return cls(kind=MenuItemKind.ACTION, action=action)

    @classmethod
    def submenu(cls, submenu: Submenu) -> "MenuItem":
        return cls(kind=MenuItemKind.SUBMENU, submenu=submenu)

    @classmethod
    def top_menu(cls, menu: TopMenu) -> "MenuItem":
        return cls(kind=MenuItemKind.SUBMENU, top_menu=menu)

    @classmethod
    def separator(cls, item_id: str, *, owner_id: str) -> "MenuItem":
        return cls(
            kind=MenuItemKind.SEPARATOR,
            item_id=item_id,
            owner_id=owner_id,
        )

    @property
    def kind(self) -> MenuItemKind:
        return self._kind

    @property
    def action_node(self) -> MenuAction | None:
        return self._action

    @property
    def submenu_node(self) -> Submenu | None:
        return self._submenu

    @property
    def top_menu_node(self) -> TopMenu | None:
        return self._top_menu

    @property
    def item_id(self) -> str | None:
        return self._item_id

    @property
    def owner_id(self) -> str:
        assert self._owner_id is not None
        return self._owner_id

    def _nested_menu(self) -> Submenu | TopMenu | None:
        return self._submenu if self._submenu is not None else self._top_menu


class MenuContribution:
    """An atomic, owner-scoped menu tree contribution."""

    __slots__ = (
        "_contribution_id",
        "_owner_id",
        "_target_menu_id",
        "_entries",
        "_placement",
    )

    def __init__(
        self,
        contribution_id: str,
        owner_id: str,
        *,
        target_menu_id: str | None,
        entries: tuple[MenuItem, ...],
        placement: MenuPlacement | None = None,
    ) -> None:
        self._contribution_id = _validate_identifier(
            contribution_id,
            "contribution_id",
        )
        self._owner_id = _validate_identifier(owner_id, "owner_id")
        if target_menu_id is not None:
            target_menu_id = _validate_identifier(target_menu_id, "target_menu_id")
        self._target_menu_id = target_menu_id
        self._entries = _validate_items(entries, "entries")
        if not self._entries:
            raise ValueError("entries must not be empty")
        if placement is not None and not isinstance(placement, MenuPlacement):
            raise TypeError("placement must be a MenuPlacement or None")
        self._placement = placement

    @property
    def contribution_id(self) -> str:
        return self._contribution_id

    @property
    def owner_id(self) -> str:
        return self._owner_id

    @property
    def target_menu_id(self) -> str | None:
        return self._target_menu_id

    @property
    def entries(self) -> tuple[MenuItem, ...]:
        return self._entries

    @property
    def placement(self) -> MenuPlacement | None:
        return self._placement


class MenuSnapshot:
    """Immutable view of one menu-tree revision."""

    __slots__ = ("_menus",)

    def __init__(self, menus: tuple[TopMenu, ...]) -> None:
        if not isinstance(menus, tuple):
            raise TypeError("menus must be a tuple")
        if any(not isinstance(menu, TopMenu) for menu in menus):
            raise TypeError("menus must contain TopMenu instances")
        self._menus = menus

    @property
    def menus(self) -> tuple[TopMenu, ...]:
        return self._menus

    def find_item(self, item_id: str) -> MenuItem:
        item_id = _validate_identifier(item_id, "item_id")
        for item in _iter_items(self._menus):
            if item.item_id == item_id:
                return item
        raise KeyError(f"menu item not found: {item_id}")

    def find_menu(self, menu_id: str) -> TopMenu | Submenu:
        menu_id = _validate_identifier(menu_id, "menu_id")
        for menu in _iter_menus(self._menus):
            if menu.menu_id == menu_id:
                return menu
        raise KeyError(f"menu not found: {menu_id}")


MenuChangedCallback: TypeAlias = Callable[[MenuSnapshot], None]


class TopMenuBar:
    """Own the Qt-independent top-menu tree and its contributions."""

    def __init__(self) -> None:
        self._menus: tuple[TopMenu, ...] = ()
        self._contributions: dict[str, MenuContribution] = {}
        self._callbacks: list[MenuChangedCallback] = []

    @property
    def menus(self) -> tuple[TopMenu, ...]:
        return self._menus

    def register_menu(
        self,
        menu: TopMenu,
        *,
        placement: MenuPlacement | None = None,
    ) -> MenuContribution:
        if not isinstance(menu, TopMenu):
            raise TypeError("menu must be a TopMenu")
        contribution = MenuContribution(
            f"{menu.owner_id}.{menu.menu_id}.menu",
            menu.owner_id,
            target_menu_id=None,
            entries=(MenuItem.top_menu(menu),),
            placement=placement,
        )
        self.register_contribution(contribution)
        return contribution

    def register_contribution(self, contribution: MenuContribution) -> None:
        if not isinstance(contribution, MenuContribution):
            raise TypeError("contribution must be a MenuContribution")
        if contribution.contribution_id in self._contributions:
            raise ValueError(
                "contribution_id already registered: "
                f"{contribution.contribution_id}",
            )
        candidate = _apply_contribution(self._menus, contribution)
        self._menus = candidate
        self._contributions[contribution.contribution_id] = contribution
        self._notify()

    def unregister_contribution(
        self,
        contribution_id: str,
        *,
        owner_id: str,
    ) -> None:
        contribution_id = _validate_identifier(
            contribution_id,
            "contribution_id",
        )
        owner_id = _validate_identifier(owner_id, "owner_id")
        try:
            contribution = self._contributions[contribution_id]
        except KeyError as exc:
            raise KeyError(
                f"contribution not registered: {contribution_id}",
            ) from exc
        if contribution.owner_id != owner_id:
            raise PermissionError(
                f"owner_id does not own contribution: {contribution_id}",
            )
        candidate = _remove_contribution(self._menus, contribution)
        self._menus = candidate
        del self._contributions[contribution_id]
        self._notify()

    def update_action(
        self,
        item_id: str,
        *,
        enabled: bool | None = None,
        visible: bool | None = None,
        checked: bool | None = None,
    ) -> None:
        item_id = _validate_identifier(item_id, "item_id")
        _validate_optional_bool(enabled, "enabled")
        _validate_optional_bool(visible, "visible")
        _validate_optional_bool(checked, "checked")
        action = _find_action(self._menus, item_id)
        if action is None:
            raise KeyError(f"Action not found: {item_id}")
        if checked is not None and not action.checkable:
            raise ValueError("checked can only be set on a checkable Action")
        next_enabled = action.enabled if enabled is None else enabled
        next_visible = action.visible if visible is None else visible
        next_checked = action.checked if checked is None else checked
        if (
            next_enabled == action.enabled
            and next_visible == action.visible
            and next_checked == action.checked
        ):
            return
        replacement = action._with_state(
            enabled=next_enabled,
            visible=next_visible,
            checked=next_checked,
        )
        candidate, replaced = _replace_action(self._menus, item_id, replacement)
        if not replaced:
            raise RuntimeError(f"failed to replace Action: {item_id}")
        self._menus = candidate
        self._notify()

    def snapshot(self) -> MenuSnapshot:
        return MenuSnapshot(self._menus)

    def subscribe(self, callback: MenuChangedCallback) -> None:
        if not callable(callback):
            raise TypeError("callback must be callable")
        if callback in self._callbacks:
            raise ValueError("callback is already subscribed")
        self._callbacks.append(callback)

    def unsubscribe(self, callback: MenuChangedCallback) -> None:
        if callback not in self._callbacks:
            raise ValueError("callback is not subscribed")
        self._callbacks.remove(callback)

    def dispatch(
        self,
        item_id: str,
        context: MenuActionContext | None = None,
    ) -> object:
        item_id = _validate_identifier(item_id, "item_id")
        action = _find_action(self._menus, item_id)
        if action is None:
            if (
                _find_item(self._menus, item_id) is not None
                or _find_menu(self._menus, item_id) is not None
            ):
                raise TypeError(f"menu item is not an Action: {item_id}")
            raise KeyError(f"Action not found: {item_id}")
        if not action.visible:
            raise RuntimeError(f"Action is not visible: {item_id}")
        if not action.enabled:
            raise RuntimeError(f"Action is disabled: {item_id}")
        if context is None:
            context = MenuActionContext()
        if not isinstance(context, MenuActionContext):
            raise TypeError("context must be a MenuActionContext or None")
        return action.handler(context)

    def _notify(self) -> None:
        snapshot = self.snapshot()
        for callback in tuple(self._callbacks):
            callback(snapshot)


def _validate_optional_bool(value: bool | None, field_name: str) -> None:
    if value is not None:
        _validate_bool(value, field_name)


def _validate_items(
    items: tuple[MenuItem, ...],
    field_name: str,
) -> tuple[MenuItem, ...]:
    if not isinstance(items, tuple):
        raise TypeError(f"{field_name} must be a tuple")
    if any(not isinstance(item, MenuItem) for item in items):
        raise TypeError(f"{field_name} must contain MenuItem instances")
    return items


def _validate_child_items(
    items: tuple[MenuItem, ...],
    field_name: str,
) -> tuple[MenuItem, ...]:
    items = _validate_items(items, field_name)
    if any(item.top_menu_node is not None for item in items):
        raise ValueError(f"{field_name} cannot contain TopMenu entries")
    return items


def _iter_menus(
    menus: Iterable[TopMenu],
) -> Iterable[TopMenu | Submenu]:
    for menu in menus:
        yield menu
        for item in menu.items:
            nested = item._nested_menu()
            if isinstance(nested, Submenu):
                yield from _iter_submenus(nested)


def _iter_submenus(submenu: Submenu) -> Iterable[Submenu]:
    yield submenu
    for item in submenu.items:
        nested = item._nested_menu()
        if isinstance(nested, Submenu):
            yield from _iter_submenus(nested)


def _iter_items(menus: Iterable[TopMenu]) -> Iterable[MenuItem]:
    for menu in menus:
        yield from _iter_child_items(menu.items)


def _iter_child_items(items: Iterable[MenuItem]) -> Iterable[MenuItem]:
    for item in items:
        yield item
        nested = item._nested_menu()
        if isinstance(nested, (TopMenu, Submenu)):
            yield from _iter_child_items(nested.items)


def _collect_ids(menus: Iterable[TopMenu]) -> set[str]:
    ids: set[str] = set()
    for menu in _iter_menus(menus):
        ids.add(menu.menu_id)
    for item in _iter_items(menus):
        if item.item_id is not None:
            ids.add(item.item_id)
    return ids


def _collect_entry_ids(entries: Iterable[MenuItem]) -> list[str]:
    ids: list[str] = []
    for item in entries:
        nested = item._nested_menu()
        if nested is not None:
            ids.append(nested.menu_id)
            ids.extend(_collect_entry_ids(nested.items))
        elif item.item_id is not None:
            ids.append(item.item_id)
    return ids


def _apply_contribution(
    menus: tuple[TopMenu, ...],
    contribution: MenuContribution,
) -> tuple[TopMenu, ...]:
    _validate_entry_owners(contribution.entries, contribution.owner_id)
    existing_ids = _collect_ids(menus)
    entry_ids = _collect_entry_ids(contribution.entries)
    if len(entry_ids) != len(set(entry_ids)):
        raise ValueError("contribution contains duplicate menu or item IDs")
    collisions = existing_ids.intersection(entry_ids)
    if collisions:
        raise ValueError(
            "menu or item ID already exists: "
            + ", ".join(sorted(collisions)),
        )
    if contribution.target_menu_id is None:
        top_menus = []
        for entry in contribution.entries:
            if entry.top_menu_node is None:
                raise ValueError(
                    "target_menu_id=None requires TopMenu entries",
                )
            top_menus.append(entry.top_menu_node)
        return _insert_nodes(
            menus,
            tuple(top_menus),
            contribution.placement,
            lambda menu: menu.menu_id,
        )
    for entry in contribution.entries:
        if entry.top_menu_node is not None:
            raise ValueError(
                "targeted contribution cannot contain TopMenu entries",
            )
    return _insert_into_target(
        menus,
        contribution.target_menu_id,
        contribution.entries,
        contribution.placement,
    )


def _insert_into_target(
    menus: tuple[TopMenu, ...],
    target_menu_id: str,
    entries: tuple[MenuItem, ...],
    placement: MenuPlacement | None,
) -> tuple[TopMenu, ...]:
    result: list[TopMenu] = []
    found = False
    for menu in menus:
        if menu.menu_id == target_menu_id:
            result.append(
                menu._with_items(
                    _insert_nodes(menu.items, entries, placement, _item_id),
                ),
            )
            found = True
            continue
        replacement, nested_found = _insert_into_menu(
            menu,
            target_menu_id,
            entries,
            placement,
        )
        result.append(replacement)
        found = found or nested_found
    if not found:
        raise KeyError(f"target menu not found: {target_menu_id}")
    return tuple(result)


def _insert_into_menu(
    menu: TopMenu,
    target_menu_id: str,
    entries: tuple[MenuItem, ...],
    placement: MenuPlacement | None,
) -> tuple[TopMenu, bool]:
    new_items: list[MenuItem] = []
    found = False
    for item in menu.items:
        nested = item.submenu_node
        if nested is None:
            new_items.append(item)
            continue
        if nested.menu_id == target_menu_id:
            replacement = nested._with_items(
                _insert_nodes(nested.items, entries, placement, _item_id),
            )
            new_items.append(MenuItem.submenu(replacement))
            found = True
            continue
        if isinstance(nested, Submenu) and nested.items:
            replacement, nested_found = _insert_into_submenu(
                nested,
                target_menu_id,
                entries,
                placement,
            )
            new_items.append(MenuItem.submenu(replacement))
            found = found or nested_found
            continue
        new_items.append(item)
    if not found:
        return menu, False
    return menu._with_items(tuple(new_items)), True


def _insert_into_submenu(
    submenu: Submenu,
    target_menu_id: str,
    entries: tuple[MenuItem, ...],
    placement: MenuPlacement | None,
) -> tuple[Submenu, bool]:
    new_items: list[MenuItem] = []
    found = False
    for item in submenu.items:
        nested = item.submenu_node
        if nested is None:
            new_items.append(item)
            continue
        if nested.menu_id == target_menu_id:
            replacement_items = _insert_nodes(
                nested.items,
                entries,
                placement,
                _item_id,
            )
            if isinstance(nested, Submenu):
                nested_replacement = nested._with_items(replacement_items)
                new_items.append(MenuItem.submenu(nested_replacement))
            else:
                new_items.append(MenuItem.top_menu(nested))
            found = True
            continue
        if isinstance(nested, Submenu):
            replacement, nested_found = _insert_into_submenu(
                nested,
                target_menu_id,
                entries,
                placement,
            )
            new_items.append(MenuItem.submenu(replacement))
            found = found or nested_found
        else:
            new_items.append(item)
    if not found:
        return submenu, False
    return submenu._with_items(tuple(new_items)), True


def _insert_nodes(
    existing: tuple[object, ...],
    entries: tuple[object, ...],
    placement: MenuPlacement | None,
    id_getter: Callable[[object], str | None],
) -> tuple[object, ...]:
    if placement is None or placement.kind is PlacementKind.APPEND:
        return existing + entries
    assert placement.anchor_id is not None
    anchor_index = next(
        (
            index
            for index, node in enumerate(existing)
            if id_getter(node) == placement.anchor_id
        ),
        None,
    )
    if anchor_index is None:
        raise KeyError(f"placement anchor not found: {placement.anchor_id}")
    if placement.kind is PlacementKind.BEFORE:
        insert_index = anchor_index
    else:
        insert_index = anchor_index + 1
    return existing[:insert_index] + entries + existing[insert_index:]


def _item_id(item: object) -> str | None:
    assert isinstance(item, MenuItem)
    return item.item_id


def _remove_contribution(
    menus: tuple[TopMenu, ...],
    contribution: MenuContribution,
) -> tuple[TopMenu, ...]:
    owned_ids = set(_collect_entry_ids(contribution.entries))
    return _remove_owned_nodes(menus, owned_ids)


def _remove_owned_nodes(
    menus: tuple[TopMenu, ...],
    owned_ids: set[str],
) -> tuple[TopMenu, ...]:
    result: list[TopMenu] = []
    for menu in menus:
        cleaned = _remove_owned_from_menu(menu, owned_ids)
        if cleaned is None:
            continue
        result.append(cleaned)
    return tuple(result)


def _remove_owned_from_menu(
    menu: TopMenu,
    owned_ids: set[str],
) -> TopMenu | None:
    items: list[MenuItem] = []
    for item in menu.items:
        if item.item_id in owned_ids:
            continue
        nested = item.submenu_node
        if nested is None:
            items.append(item)
            continue
        nested = _remove_owned_from_nested(nested, owned_ids)
        if nested is None:
            continue
        if isinstance(nested, Submenu):
            items.append(MenuItem.submenu(nested))
        else:
            items.append(MenuItem.top_menu(nested))
    if menu.menu_id in owned_ids and not items:
        return None
    return menu._with_items(tuple(items))


def _remove_owned_from_nested(
    nested: Submenu | TopMenu,
    owned_ids: set[str],
) -> Submenu | TopMenu | None:
    if isinstance(nested, Submenu):
        return _remove_owned_from_submenu(nested, owned_ids)
    return _remove_owned_from_menu(nested, owned_ids)


def _remove_owned_from_submenu(
    submenu: Submenu,
    owned_ids: set[str],
) -> Submenu | None:
    items: list[MenuItem] = []
    for item in submenu.items:
        if item.item_id in owned_ids:
            continue
        nested = item.submenu_node
        if nested is None:
            items.append(item)
            continue
        nested = _remove_owned_from_nested(nested, owned_ids)
        if nested is None:
            continue
        if isinstance(nested, Submenu):
            items.append(MenuItem.submenu(nested))
        else:
            items.append(MenuItem.top_menu(nested))
    if submenu.menu_id in owned_ids and not items:
        return None
    return submenu._with_items(tuple(items))


def _validate_entry_owners(
    entries: Iterable[MenuItem],
    owner_id: str,
) -> None:
    for item in entries:
        if item.owner_id != owner_id:
            raise ValueError(
                f"menu node owner does not match contribution owner: {item.item_id}",
            )
        nested = item._nested_menu()
        if nested is not None:
            if nested.owner_id != owner_id:
                raise ValueError(
                    f"menu node owner does not match contribution owner: "
                    f"{nested.menu_id}",
                )
            _validate_entry_owners(nested.items, owner_id)


def _find_item(
    menus: Iterable[TopMenu],
    item_id: str,
) -> MenuItem | None:
    for item in _iter_items(menus):
        if item.item_id == item_id:
            return item
    return None


def _find_action(
    menus: Iterable[TopMenu],
    item_id: str,
) -> MenuAction | None:
    item = _find_item(menus, item_id)
    if item is None:
        return None
    return item.action_node


def _find_menu(
    menus: Iterable[TopMenu],
    menu_id: str,
) -> TopMenu | Submenu | None:
    for menu in _iter_menus(menus):
        if menu.menu_id == menu_id:
            return menu
    return None


def _replace_action(
    menus: tuple[TopMenu, ...],
    item_id: str,
    replacement: MenuAction,
) -> tuple[tuple[TopMenu, ...], bool]:
    result: list[TopMenu] = []
    replaced = False
    for menu in menus:
        new_items, found = _replace_action_in_items(menu.items, item_id, replacement)
        result.append(menu._with_items(new_items))
        replaced = replaced or found
    return tuple(result), replaced


def _replace_action_in_items(
    items: tuple[MenuItem, ...],
    item_id: str,
    replacement: MenuAction,
) -> tuple[tuple[MenuItem, ...], bool]:
    result: list[MenuItem] = []
    replaced = False
    for item in items:
        if item.action_node is not None and item.action_node.item_id == item_id:
            result.append(MenuItem.action(replacement))
            replaced = True
            continue
        nested = item.submenu_node
        if isinstance(nested, Submenu):
            nested_items, nested_replaced = _replace_action_in_items(
                nested.items,
                item_id,
                replacement,
            )
            result.append(MenuItem.submenu(nested._with_items(nested_items)))
            replaced = replaced or nested_replaced
            continue
        if isinstance(nested, TopMenu):
            nested_items, nested_replaced = _replace_action_in_items(
                nested.items,
                item_id,
                replacement,
            )
            result.append(MenuItem.top_menu(nested._with_items(nested_items)))
            replaced = replaced or nested_replaced
            continue
        result.append(item)
    return tuple(result), replaced


__all__ = [
    "MenuAction",
    "MenuActionContext",
    "MenuActionHandler",
    "MenuChangedCallback",
    "MenuContribution",
    "MenuItem",
    "MenuItemKind",
    "MenuPlacement",
    "MenuSnapshot",
    "PlacementKind",
    "Submenu",
    "TopMenu",
    "TopMenuBar",
]
